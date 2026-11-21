"""Đọc video file hoặc camera USB với một giao diện chung.

- Video file: mặc định dùng OpenCV (backend FFmpeg). Có tùy chọn GStreamer giải mã
  phần cứng (nvv4l2decoder) nhưng đang ở mức thử nghiệm.
- Camera: GStreamer v4l2src MJPG (mặc định) hoặc OpenCV V4L2. Camera luôn trả về
  frame MỚI NHẤT (luồng đọc riêng, bỏ frame cũ) để không bị trễ.

Chạy thử: python -m src.common.video_source <ten_video | camera> [--frames 300]
"""
import argparse
import os
import re
import shutil
import subprocess
import threading
import time

import cv2

from src.common import config as config_mod

CAMERA_SPEC = "camera"
HEVC_CODECS = ("hvc1", "hev1", "hevc", "h265")


def fourcc_to_str(value):
    """Đổi số FOURCC của OpenCV thành chuỗi 4 ký tự (vd 'avc1', 'hvc1')."""
    value = int(value)
    chars = [chr((value >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(c if 32 <= ord(c) < 127 else "?" for c in chars)


def list_videos(videos_dir, extensions=None):
    """Liệt kê video trong thư mục (không đệ quy), sắp theo tên."""
    extensions = [e.lower() for e in (extensions or [".mp4", ".mov", ".avi", ".mkv", ".m4v"])]
    if not videos_dir or not os.path.isdir(videos_dir):
        return []
    names = []
    for name in sorted(os.listdir(videos_dir)):
        path = os.path.join(videos_dir, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in extensions:
            names.append(path)
    return names


def get_rotation(path):
    """Đọc góc xoay trong metadata (video điện thoại) bằng ffprobe.

    OpenCV 4.2 KHÔNG tự xoay theo metadata nên cần biết để cảnh báo.
    Trả về số độ (0/90/180/270) hoặc None nếu không có ffprobe / không đọc được.
    """
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    cmd = [ffprobe, "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream_tags=rotate:stream_side_data=rotation",
           "-of", "default=nw=1", path]
    try:
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             timeout=15).stdout.decode("utf-8", "ignore")
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"(?:rotate|rotation)=(-?\d+)", out)
    if not match:
        return 0
    return int(match.group(1)) % 360


def probe_video(path, check_mid=True):
    """Lấy thông tin cơ bản của video và thử đọc frame đầu / giữa."""
    info = {"path": path, "name": os.path.basename(path), "opened": False,
            "size_mb": round(os.path.getsize(path) / 1e6, 1) if os.path.isfile(path) else 0}
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return info
    info["opened"] = True
    info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    info["fps"] = round(float(cap.get(cv2.CAP_PROP_FPS) or 0.0), 2)
    info["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    info["duration_s"] = round(info["frame_count"] / info["fps"], 1) if info["fps"] > 0 else 0
    info["codec"] = fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
    info["is_hevc"] = info["codec"].lower() in HEVC_CODECS
    ok, _ = cap.read()
    info["read_first"] = bool(ok)
    if check_mid and info["frame_count"] > 2:
        cap.set(cv2.CAP_PROP_POS_FRAMES, info["frame_count"] // 2)
        ok, _ = cap.read()
        info["read_mid"] = bool(ok)
    cap.release()
    return info


def build_camera_pipeline(cam_cfg):
    """Pipeline GStreamer cho C270: MJPG -> jpegdec -> BGR, appsink chỉ giữ frame mới nhất."""
    return ("v4l2src device={dev} ! image/jpeg,width={w},height={h},framerate={fps}/1 ! "
            "jpegdec ! videoconvert ! video/x-raw,format=BGR ! "
            "appsink drop=true max-buffers=1 sync=false").format(
                dev=cam_cfg.get("device", "/dev/video0"), w=cam_cfg.get("width", 1280),
                h=cam_cfg.get("height", 720), fps=cam_cfg.get("fps", 30))


def build_hw_file_pipeline(path, codec):
    """Pipeline GStreamer giải mã phần cứng cho file mp4/mov (thử nghiệm, chưa kiểm tra trên máy bạn)."""
    parser = "h265parse" if codec.lower() in HEVC_CODECS else "h264parse"
    return ("filesrc location=\"{p}\" ! qtdemux ! queue ! {parser} ! nvv4l2decoder ! "
            "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! "
            "appsink sync=false").format(p=path, parser=parser)


def resolve_source(spec, cfg):
    """Đổi tên video (hoặc 'camera') thành đường dẫn thật. Trả về (is_camera, path)."""
    if spec == CAMERA_SPEC:
        return True, None
    if os.path.isabs(os.path.expanduser(spec)):
        return False, os.path.expanduser(spec)
    videos_dir = config_mod.get(cfg, "paths.videos_dir")
    candidate = os.path.join(videos_dir, spec)
    if os.path.isfile(candidate):
        return False, candidate
    # Cho phép truyền đường dẫn tương đối từ thư mục hiện tại
    return False, os.path.abspath(spec)


class _LatestFrameReader(object):
    """Luồng đọc camera liên tục, chỉ giữ frame mới nhất."""

    def __init__(self, cap):
        self.cap = cap
        self._lock = threading.Condition()
        self._frame = None
        self._seq = 0
        self._last_given = 0
        self._running = True
        self.failed = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        fail_count = 0
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                fail_count += 1
                if fail_count > 50:
                    self.failed = True
                    with self._lock:
                        self._lock.notify_all()
                    break
                time.sleep(0.02)
                continue
            fail_count = 0
            with self._lock:
                self._frame = frame
                self._seq += 1
                self._lock.notify_all()

    def read(self, timeout=2.0):
        with self._lock:
            end = time.time() + timeout
            while self._seq == self._last_given and not self.failed:
                remain = end - time.time()
                if remain <= 0:
                    return False, None
                self._lock.wait(remain)
            if self.failed and self._seq == self._last_given:
                return False, None
            self._last_given = self._seq
            return True, self._frame

    def stop(self):
        self._running = False
        self._thread.join(timeout=2.0)


class VideoSource(object):
    """Nguồn video chung cho file và camera."""

    def __init__(self, spec, cfg):
        self.spec = spec
        self.cfg = cfg
        self.is_camera, self.path = resolve_source(spec, cfg)
        self.cap = None
        self._reader = None
        self.backend = None
        self.width = 0
        self.height = 0
        self.fps = 0.0
        self.frame_count = 0
        self.codec = ""
        self.position = 0  # số frame đã đọc

    @property
    def name(self):
        return CAMERA_SPEC if self.is_camera else os.path.basename(self.path)

    def open(self):
        if self.is_camera:
            self._open_camera()
        else:
            self._open_file()
        self.position = 0
        return self

    def _open_file(self):
        if not os.path.isfile(self.path):
            raise IOError("Không tìm thấy video: %s" % self.path)
        # Lấy thông tin bằng OpenCV trước (GStreamer không cho biết số frame)
        info = probe_video(self.path, check_mid=False)
        if not info["opened"]:
            raise IOError("OpenCV không mở được video: %s (thử ./run.sh convert)" % self.path)
        self.width, self.height = info["width"], info["height"]
        self.fps, self.frame_count, self.codec = info["fps"] or 30.0, info["frame_count"], info["codec"]
        decoder = config_mod.get(self.cfg, "video.decoder", "opencv")
        if decoder == "gstreamer_hw":
            self.cap = cv2.VideoCapture(build_hw_file_pipeline(self.path, self.codec), cv2.CAP_GSTREAMER)
            self.backend = "gstreamer_hw"
            if not self.cap.isOpened():
                self.cap = None
        if self.cap is None:
            self.cap = cv2.VideoCapture(self.path)
            self.backend = "opencv"
        if not self.cap.isOpened():
            raise IOError("Không mở được video: %s" % self.path)

    def _open_camera(self):
        cam = self.cfg.get("camera") or {}
        device = cam.get("device", "/dev/video0")
        if not os.path.exists(device):
            raise IOError("Không thấy camera %s (cắm lại USB hoặc kiểm tra ls /dev/video*)" % device)
        cap = None
        if cam.get("backend", "gstreamer") == "gstreamer":
            cap = cv2.VideoCapture(build_camera_pipeline(cam), cv2.CAP_GSTREAMER)
            self.backend = "gstreamer"
            if not cap.isOpened():
                cap = None
        if cap is None:
            match = re.search(r"(\d+)$", device)
            index = int(match.group(1)) if match else 0
            cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cam.get("format", "MJPG")))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam.get("width", 1280))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam.get("height", 720))
            cap.set(cv2.CAP_PROP_FPS, cam.get("fps", 30))
            self.backend = "v4l2"
        if not cap.isOpened():
            raise IOError("Không mở được camera %s" % device)
        self.cap = cap
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or cam.get("width", 1280)
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or cam.get("height", 720)
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or float(cam.get("fps", 30))
        self.frame_count = 0
        self.codec = "MJPG"
        self._reader = _LatestFrameReader(cap)

    def read(self):
        """Đọc frame tiếp theo. Trả về (ok, frame BGR)."""
        if self.cap is None:
            return False, None
        if self._reader is not None:
            ok, frame = self._reader.read()
        else:
            ok, frame = self.cap.read()
        if ok:
            self.position += 1
        return ok, frame

    def restart(self):
        """Phát lại video từ đầu (chỉ cho file)."""
        if self.is_camera:
            return
        self.release()
        self.open()

    def release(self):
        if self._reader is not None:
            self._reader.stop()
            self._reader = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def describe(self):
        return {"source": self.name, "is_camera": self.is_camera, "backend": self.backend,
                "width": self.width, "height": self.height, "fps": round(self.fps, 2),
                "frame_count": self.frame_count, "codec": self.codec}


def main():
    """Chạy thử đọc nguồn video: đo tốc độ đọc và lưu 1 ảnh chụp."""
    parser = argparse.ArgumentParser(description="Đọc thử video hoặc camera")
    parser.add_argument("source", help="tên file trong videos_dir, đường dẫn, hoặc 'camera'")
    parser.add_argument("--config", default=None)
    parser.add_argument("--frames", type=int, default=300, help="số frame đọc thử")
    args = parser.parse_args()

    cfg = config_mod.load_config(args.config)
    config_mod.ensure_dirs(cfg)
    src = VideoSource(args.source, cfg).open()
    print("Nguồn:", src.describe())
    t0 = time.time()
    count, last = 0, None
    while count < args.frames:
        ok, frame = src.read()
        if not ok:
            break
        last = frame
        count += 1
    dt = time.time() - t0
    src.release()
    if last is None:
        print("FAIL: không đọc được frame nào")
        raise SystemExit(1)
    out_dir = config_mod.get(cfg, "paths.snapshots_dir")
    os.makedirs(out_dir, exist_ok=True)
    stem = "camera" if src.is_camera else os.path.splitext(src.name)[0]
    out_path = os.path.join(out_dir, "%s_probe.jpg" % stem)
    cv2.imwrite(out_path, last)
    print("Đọc %d frame trong %.2f s -> %.1f fps (fps gốc %.2f)" % (count, dt, count / max(dt, 1e-6), src.fps))
    print("Ảnh chụp frame cuối:", out_path)


if __name__ == "__main__":
    main()
