#!/usr/bin/env python3
"""Kiểm tra môi trường Jetson cho traffic_monitor. In PASS / WARN / FAIL từng mục.

  PASS = đạt
  WARN = chạy được nhưng cần chú ý (thiếu thứ của mốc sau, video HEVC chậm...)
  FAIL = phải sửa trước khi chạy

Dùng: ./run.sh check [--quick] [--camera] [--skip-libs]
  --quick      bỏ đo tốc độ giải mã video
  --camera     mở thử camera USB và đọc vài frame
  --skip-libs  bỏ kiểm tra torch/transformers (nhanh hơn, dùng khi test trên PC)
  --models     nạp thử YOLO11n và YOLOv8n (engine, lỗi thì .pt) và detect 1 ảnh
"""
import argparse
import os
import platform
import shutil
import socket
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # giống run.sh, đặt trước khi nạp numpy

RESULTS = []
COLORS = {"PASS": "\033[32m", "WARN": "\033[33m", "FAIL": "\033[31m"}


def report(status, item, detail=""):
    RESULTS.append(status)
    color = COLORS.get(status, "") if sys.stdout.isatty() else ""
    reset = "\033[0m" if color else ""
    print("  [%s%s%s] %-34s %s" % (color, status, reset, item, detail))


def section(title):
    print("\n== %s" % title)


# --------------------------------------------------------------------------
def check_python_and_libs(skip_libs):
    section("Python và thư viện")
    ver = platform.python_version()
    report("PASS" if ver.startswith("3.8") else "WARN", "Python", "%s (Jetson dùng 3.8.10)" % ver)
    venv = os.environ.get("VIRTUAL_ENV", "")
    report("PASS" if venv.endswith("envs/traffic") else "WARN", "venv", venv or "chưa activate ~/envs/traffic")

    try:
        import numpy
        report("PASS" if numpy.__version__ == "1.23.5" else "FAIL", "numpy == 1.23.5", numpy.__version__)
    except ImportError as exc:
        report("FAIL", "numpy", str(exc))

    try:
        import cv2
        build = cv2.getBuildInformation()
        gst = any("GStreamer" in l and "YES" in l for l in build.splitlines())
        report("PASS" if gst else "FAIL", "OpenCV có GStreamer",
               "%s %s" % (cv2.__version__, os.path.dirname(cv2.__file__)))
    except ImportError as exc:
        report("FAIL", "OpenCV", str(exc))

    # Gói opencv-python cài bằng pip sẽ che mất OpenCV hệ thống (không có GStreamer)
    try:
        from importlib import metadata
        bad = []
        for dist in ("opencv-python", "opencv-python-headless", "opencv-contrib-python"):
            try:
                bad.append("%s %s" % (dist, metadata.version(dist)))
            except metadata.PackageNotFoundError:
                pass
        report("FAIL" if bad else "PASS", "Không có opencv-python từ pip",
               ("đang có: " + ", ".join(bad) + " -> pip uninstall") if bad else "")
    except ImportError:
        pass

    for module, label in (("yaml", "PyYAML"), ("flask", "Flask")):
        try:
            mod = __import__(module)
            version = getattr(mod, "__version__", "")
            if not version:
                try:
                    from importlib import metadata
                    version = metadata.version(label)
                except Exception:
                    version = "?"
            report("PASS", label, version)
        except ImportError:
            report("FAIL", label, "chưa cài -> chạy ./install.sh")

    if skip_libs:
        report("WARN", "torch / ultralytics / ...", "bỏ qua (--skip-libs)")
        return

    try:
        import torch
        cuda = torch.cuda.is_available()
        detail = "%s, CUDA=%s" % (torch.__version__, cuda)
        if cuda:
            x = torch.ones(256, 256, device="cuda")
            detail += ", GPU=%s, phép tính thử=%s" % (torch.cuda.get_device_name(0), float((x @ x)[0, 0]))
        report("PASS" if cuda else "FAIL", "torch có CUDA", detail)
    except Exception as exc:
        report("FAIL", "torch", str(exc))

    optional = [("torchvision", "torchvision", "WARN"), ("tensorrt", "TensorRT", "WARN"),
                ("scipy", "scipy (ByteTrack)", "FAIL"),
                ("ultralytics", "ultralytics (detector)", "FAIL"),
                ("deep_sort_realtime", "deep-sort-realtime (DeepSORT)", "FAIL"),
                ("transformers", "transformers (không bắt buộc)", "WARN")]
    for module, label, level in optional:
        try:
            mod = __import__(module)
            report("PASS", label, getattr(mod, "__version__", "?"))
        except Exception as exc:
            report(level, label, "không import được: %s" % exc)


# --------------------------------------------------------------------------
def check_config(config_path):
    section("Config")
    from src.common import config as config_mod
    try:
        cfg = config_mod.load_config(config_path)
        report("PASS", "Đọc config", cfg["_config_path"])
    except Exception as exc:
        report("FAIL", "Đọc config", str(exc))
        return None
    created = config_mod.ensure_dirs(cfg)
    for folder in created:
        report("PASS", "Tạo thư mục", folder)
    out_dir = config_mod.get(cfg, "paths.output_dir")
    try:
        test_file = os.path.join(out_dir, ".write_test")
        with open(test_file, "w") as f:
            f.write("ok")
        os.remove(test_file)
        report("PASS", "Ghi được outputs/", out_dir)
    except OSError as exc:
        report("FAIL", "Ghi được outputs/", str(exc))
    return cfg


def check_models(cfg):
    section("Model (không nằm trong zip)")
    models = cfg.get("models") or {}
    for name in ("yolo11n", "yolov8n"):
        m = models.get(name) or {}
        engine, weights = m.get("engine"), m.get("weights")
        has_engine = bool(engine) and os.path.isfile(engine)
        has_weights = bool(weights) and os.path.isfile(weights)
        if has_engine:
            report("PASS", "%s engine" % name, "%s (%.1f MB)" % (engine, os.path.getsize(engine) / 1e6))
        else:
            report("WARN" if has_weights else "FAIL", "%s engine" % name, "không thấy %s" % engine)
        report("PASS" if has_weights else "WARN", "%s .pt (fallback)" % name,
               weights if has_weights else "không thấy %s" % weights)
    pre = (models.get("prelabel") or {}).get("weights")
    report("PASS" if pre and os.path.isfile(pre) else "WARN", "yolo11s.pt (gán nhãn sơ bộ)", str(pre))


def check_model_loading(cfg):
    section("Nạp thử detector")
    import numpy as np
    from src.detectors import create_detector
    for name in (cfg.get("detector") or {}).get("options", ["yolo11n", "yolov8n"]):
        try:
            start = time.time()
            detector = create_detector(name, cfg)
            load_s = time.time() - start
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            detector.detect(frame)
            status = "PASS" if detector.backend == "engine" else "WARN"
            note = "" if detector.backend == "engine" else " (engine lỗi, đang dùng .pt: %s)" % detector.load_errors
            report(status, "Nạp %s" % name, "backend=%s, nạp %.1f s, detect %.1f ms%s" % (
                detector.backend, load_s, detector.last_time_ms, note))
            del detector
        except Exception as exc:
            report("FAIL", "Nạp %s" % name, str(exc))


def check_videos(cfg, quick):
    section("Video mới")
    from src.common import config as config_mod
    from src.common.video_source import get_rotation, list_videos, probe_video
    import cv2

    videos_dir = config_mod.get(cfg, "paths.videos_dir")
    paths = list_videos(videos_dir, config_mod.get(cfg, "video.extensions"))
    if not paths:
        report("FAIL", "Có video trong videos_dir", "chưa có video nào trong %s" % videos_dir)
        return
    report("PASS", "Có video trong videos_dir", "%d video trong %s" % (len(paths), videos_dir))
    has_ffprobe = shutil.which("ffprobe") is not None
    for path in paths:
        name = os.path.basename(path)
        info = probe_video(path)
        if not info["opened"] or not info.get("read_first"):
            report("FAIL", name, "OpenCV không đọc được -> ./run.sh convert %s" % name)
            continue
        detail = "%dx%d | %.2f fps | %d frame (~%.0f s) | %s | %.0f MB" % (
            info["width"], info["height"], info["fps"], info["frame_count"], info["duration_s"],
            info["codec"], info["size_mb"])
        report("PASS" if info.get("read_mid", True) else "WARN", name, detail)
        if not info.get("read_mid", True):
            report("WARN", "  nhảy tới giữa video", "không đọc được frame giữa (có thể ảnh hưởng cắt frame GT)")

        if info["width"] < info["height"]:
            report("WARN", "  video dọc", "rộng < cao: kiểm tra ảnh có bị xoay không (./run.sh probe %s)" % name)
        if info["width"] < 1280:
            report("WARN", "  độ phân giải thấp", "rộng %d px: xe máy ở xa sẽ rất nhỏ" % info["width"])
        if info["duration_s"] and info["duration_s"] < 60:
            report("WARN", "  video ngắn", "%.0f s: có thể không đủ chu kỳ đèn để dò đèn" % info["duration_s"])
        if has_ffprobe:
            rotation = get_rotation(path)
            if rotation:
                report("WARN", "  metadata xoay %d độ" % rotation,
                       "OpenCV 4.2 không tự xoay -> ./run.sh convert %s --force" % name)

        if not quick:
            # Đo tốc độ giải mã thuần (chưa có detect) trên 150 frame
            cap = cv2.VideoCapture(path)
            start = time.time()
            count = 0
            while count < 150:
                ok, _ = cap.read()
                if not ok:
                    break
                count += 1
            cap.release()
            decode_fps = count / max(time.time() - start, 1e-6)
            enough = decode_fps >= info["fps"] * 1.5
            status = "PASS" if enough else "WARN"
            hint = "" if enough else " -> giải mã chậm, nên ./run.sh convert %s" % name
            report(status, "  tốc độ giải mã", "%.0f fps (gốc %.0f fps)%s" % (decode_fps, info["fps"], hint))
        if info.get("is_hevc"):
            report("WARN", "  codec HEVC", "đọc được, nhưng nên chuyển sang H.264: ./run.sh convert %s" % name)
        from src.scene.scene_io import load_scene
        scene = load_scene(cfg, name)
        if scene is None:
            report("WARN", "  hiệu chỉnh cảnh", "chưa có -> ./run.sh calibrate %s (hoặc nút trên web)" % name)
        else:
            missing = [k for k, v in (("vạch dừng", scene.get("stop_line")), ("đèn chính", scene.get("main_light") is not None),
                                      ("vỉa hè", scene.get("sidewalks"))) if not v]
            report("WARN" if missing else "PASS", "  hiệu chỉnh cảnh",
                   "%s%s" % (scene.get("source", "?"), (", thiếu: " + ", ".join(missing)) if missing else ""))


def check_camera(cfg, try_open):
    section("Camera USB")
    from src.common import config as config_mod
    device = config_mod.get(cfg, "camera.device", "/dev/video0")
    if not os.path.exists(device):
        report("WARN", "Camera %s" % device, "không thấy thiết bị (chỉ cần khi dùng camera)")
        return
    report("PASS", "Camera %s" % device, "có thiết bị")
    if not try_open:
        report("WARN", "Mở thử camera", "bỏ qua (thêm --camera để thử)")
        return
    from src.common.video_source import VideoSource
    try:
        src = VideoSource("camera", cfg).open()
        start, count = time.time(), 0
        while count < 60:
            ok, _ = src.read()
            if not ok:
                break
            count += 1
        fps = count / max(time.time() - start, 1e-6)
        desc = src.describe()
        src.release()
        report("PASS" if count >= 30 else "FAIL", "Đọc camera",
               "%d frame, %.1f fps, %dx%d, backend=%s" % (count, fps, desc["width"], desc["height"], desc["backend"]))
    except Exception as exc:
        report("FAIL", "Đọc camera", str(exc))


def check_tools_and_web(cfg):
    section("Công cụ và web")
    from src.common import config as config_mod
    for tool, need in (("gst-launch-1.0", "chuyển HEVC bằng phần cứng"), ("ffmpeg", "chuyển video dự phòng"),
                       ("ffprobe", "đọc metadata xoay")):
        path = shutil.which(tool)
        report("PASS" if path else "WARN", tool, path or "không có (%s)" % need)
    gt_dir = config_mod.get(cfg, "paths.ground_truth_dir")
    frames = os.path.join(gt_dir, "frames")
    gt_imgs = os.path.join(gt_dir, "gt", "images")
    n_frames = len(os.listdir(frames)) if os.path.isdir(frames) else 0
    n_gt = len(os.listdir(gt_imgs)) if os.path.isdir(gt_imgs) else 0
    report("PASS" if n_frames else "WARN", "GT bước 1 (frame cắt)", "%d ảnh%s" % (n_frames, "" if n_frames else " -> ./run.sh gt-extract"))
    report("PASS" if n_gt else "WARN", "GT bước 2 (đã nhập Roboflow)",
           "%d ảnh%s" % (n_gt, "" if n_gt else " -> ./run.sh gt-import <file_export.zip>"))
    port = int(config_mod.get(cfg, "web.port", 8080))
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("0.0.0.0", port))
        report("PASS", "Cổng web %d" % port, "còn trống")
    except OSError:
        report("WARN", "Cổng web %d" % port, "đang bị dùng (web đang chạy, hoặc chương trình khác)")
    finally:
        sock.close()
    free_gb = shutil.disk_usage(os.path.expanduser("~")).free / 2 ** 30
    report("PASS" if free_gb > 10 else "WARN", "Dung lượng trống", "%.0f GB" % free_gb)


def main():
    parser = argparse.ArgumentParser(description="Kiểm tra môi trường traffic_monitor")
    parser.add_argument("--config", default=os.path.join(ROOT, "config", "default.yaml"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--skip-libs", action="store_true")
    parser.add_argument("--models", action="store_true")
    args = parser.parse_args()

    print("traffic_monitor check_env  |  %s  |  %s" % (platform.node(), time.strftime("%Y-%m-%d %H:%M:%S")))
    check_python_and_libs(args.skip_libs)
    cfg = check_config(args.config)
    if cfg is not None:
        check_models(cfg)
        if args.models:
            check_model_loading(cfg)
        check_videos(cfg, args.quick)
        check_camera(cfg, args.camera)
        check_tools_and_web(cfg)

    n_fail, n_warn = RESULTS.count("FAIL"), RESULTS.count("WARN")
    print("\nTổng kết: %d PASS, %d WARN, %d FAIL" % (RESULTS.count("PASS"), n_warn, n_fail))
    if n_fail:
        print("=> Còn FAIL: sửa các mục FAIL rồi chạy lại. Gửi toàn bộ output nếu không tự sửa được.")
    else:
        print("=> Không có FAIL. WARN chỉ là lưu ý.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
