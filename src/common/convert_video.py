"""Chuyển video HEVC (H.265) sang H.264 để OpenCV đọc nhanh và ổn định.

Cách làm:
- gst: GStreamer giải mã + mã hóa bằng phần cứng Jetson (nvv4l2decoder -> nvv4l2h264enc),
  không cần sudo. Bỏ âm thanh. Có xoay ảnh theo metadata (flip-method của nvvidconv).
- ffmpeg: dùng /usr/bin/ffmpeg (libx264, CPU, chậm hơn), ffmpeg tự xoay theo metadata.
- auto: thử gst trước, lỗi thì dùng ffmpeg.

Dùng: ./run.sh convert <ten_video|--all> [--method gst|ffmpeg] [--fps 30] [--force]
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

from src.common import config as config_mod
from src.common.video_source import HEVC_CODECS, get_rotation, list_videos, probe_video

# Góc xoay trong metadata -> flip-method của nvvidconv
# (0 = giữ nguyên, 1 = xoay ngược kim 90, 2 = xoay 180, 3 = xoay thuận kim 90)
# GIẢ ĐỊNH: rotate=90 nghĩa là cần xoay thuận kim 90 độ khi hiển thị. Cần kiểm tra lại bằng ảnh.
ROTATION_TO_FLIP = {0: 0, 90: 3, 180: 2, 270: 1}


def build_gst_command(src, dst, codec, bitrate_kbps, target_fps, rotation):
    parser = "h265parse" if codec.lower() in HEVC_CODECS else "h264parse"
    flip = ROTATION_TO_FLIP.get(rotation or 0, 0)
    parts = ["gst-launch-1.0", "-e", "filesrc", "location=%s" % src, "!", "qtdemux", "name=demux",
             "demux.video_0", "!", "queue", "!", parser, "!", "nvv4l2decoder", "!",
             "nvvidconv", "flip-method=%d" % flip, "!", "video/x-raw,format=I420"]
    if target_fps and target_fps > 0:
        parts += ["!", "videorate", "!", "video/x-raw,framerate=%d/1" % int(target_fps)]
    parts += ["!", "nvvidconv", "!", "video/x-raw(memory:NVMM),format=I420", "!",
              "nvv4l2h264enc", "bitrate=%d" % (int(bitrate_kbps) * 1000), "!", "h264parse", "!",
              "mp4mux", "!", "filesink", "location=%s" % dst]
    return parts


def build_ffmpeg_command(src, dst, bitrate_kbps, target_fps):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src, "-an",
           "-c:v", "libx264", "-preset", "veryfast", "-b:v", "%dk" % int(bitrate_kbps),
           "-pix_fmt", "yuv420p"]
    if target_fps and target_fps > 0:
        cmd += ["-r", str(int(target_fps))]
    return cmd + [dst]


def _run(cmd):
    print("  $", " ".join(cmd))
    t0 = time.time()
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        tail = result.stdout.decode("utf-8", "ignore").strip().splitlines()[-8:]
        print("  Lỗi (mã %d):\n    %s" % (result.returncode, "\n    ".join(tail)))
    return result.returncode == 0, time.time() - t0


def convert_one(path, cfg, method, target_fps, force=False):
    info = probe_video(path, check_mid=False)
    name = os.path.basename(path)
    if not info["opened"]:
        print("[FAIL] %s: OpenCV không mở được, vẫn thử chuyển đổi" % name)
        info.setdefault("codec", "hvc1")
    elif not info.get("is_hevc") and not force:
        print("[SKIP] %s: codec=%s, không phải HEVC (dùng --force nếu vẫn muốn chuyển)" % (name, info["codec"]))
        return True

    stem = os.path.splitext(name)[0]
    dst = os.path.join(os.path.dirname(path), stem + "_h264.mp4")
    tmp = dst + ".part.mp4"
    rotation = get_rotation(path)
    bitrate = config_mod.get(cfg, "convert.bitrate_kbps", 10000)
    print("[...] %s: codec=%s %sx%s %s fps, xoay=%s -> %s" % (
        name, info.get("codec"), info.get("width"), info.get("height"), info.get("fps"),
        rotation, os.path.basename(dst)))

    ok = False
    if method in ("auto", "gst") and shutil.which("gst-launch-1.0"):
        ok, dt = _run(build_gst_command(path, tmp, info.get("codec", "hvc1"), bitrate, target_fps, rotation))
        ok = ok and os.path.isfile(tmp) and probe_video(tmp, check_mid=False).get("read_first", False)
        if not ok and method == "gst":
            return False
    if not ok and method in ("auto", "ffmpeg"):
        if not shutil.which("ffmpeg"):
            print("[FAIL] không có ffmpeg")
            return False
        ok, dt = _run(build_ffmpeg_command(path, tmp, bitrate, target_fps))
    if not ok:
        print("[FAIL] %s: chuyển đổi thất bại" % name)
        if os.path.exists(tmp):
            os.remove(tmp)
        return False

    os.replace(tmp, dst)
    out = probe_video(dst)
    print("[OK]  %s: %sx%s %s fps codec=%s, %.0f s xử lý" % (
        os.path.basename(dst), out.get("width"), out.get("height"), out.get("fps"), out.get("codec"), dt))

    # Chuyển file gốc ra khỏi videos_dir để các bước sau không xử lý trùng
    if config_mod.get(cfg, "convert.move_original", True):
        orig_dir = config_mod.get(cfg, "paths.videos_original_dir")
        os.makedirs(orig_dir, exist_ok=True)
        shutil.move(path, os.path.join(orig_dir, name))
        print("      file gốc đã chuyển sang", orig_dir)
    return True


def main():
    parser = argparse.ArgumentParser(description="Chuyển HEVC sang H.264")
    parser.add_argument("video", nargs="?", help="tên file trong videos_dir (hoặc đường dẫn)")
    parser.add_argument("--all", action="store_true", help="chuyển mọi video HEVC trong videos_dir")
    parser.add_argument("--method", choices=["auto", "gst", "ffmpeg"], default=None)
    parser.add_argument("--fps", type=int, default=None, help="fps đầu ra (0 = giữ nguyên)")
    parser.add_argument("--force", action="store_true", help="chuyển cả video không phải HEVC")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = config_mod.load_config(args.config)
    method = args.method or config_mod.get(cfg, "convert.method", "auto")
    target_fps = args.fps if args.fps is not None else config_mod.get(cfg, "convert.target_fps", 0)
    videos_dir = config_mod.get(cfg, "paths.videos_dir")

    if args.all:
        paths = list_videos(videos_dir, config_mod.get(cfg, "video.extensions"))
        paths = [p for p in paths if not p.endswith("_h264.mp4")]
    elif args.video:
        candidate = os.path.join(videos_dir, args.video)
        paths = [candidate if os.path.isfile(candidate) else os.path.abspath(args.video)]
    else:
        parser.print_help()
        return 2
    if not paths:
        print("Không có video nào trong", videos_dir)
        return 1
    results = [convert_one(p, cfg, method, target_fps, args.force) for p in paths]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
