"""Web một cổng (Flask). Viết tương thích Flask 1.1 (bản có sẵn trên Jetson) và Flask 2/3.

API:
  GET  /                      giao diện (src/web/static/index.html)
  GET  /api/options           danh sách detector, tracker, mặc định, phiên bản
  GET  /api/videos            danh sách video trong videos_dir + thông tin
  POST /api/upload            upload video (form field "file")
  POST /api/monitor/start     {"source": "<ten_file>|camera", "detector": ..., "tracker": ...}
  POST /api/monitor/detector  {"detector": "yolov8n"} đổi detector khi đang chạy
  POST /api/monitor/stop
  GET  /api/monitor/status
  GET  /stream.mjpg           luồng MJPEG của phiên đang chạy
  GET  /api/scene/<video>              cảnh đã hiệu chỉnh + tiến độ calibrate + ảnh kiểm tra
  POST /api/scene/<video>              lưu cảnh đã sửa trên web
  POST /api/scene/<video>/calibrate    chạy hiệu chỉnh tự động (tiến trình riêng)
  POST /api/scene/<video>/derive       tính lại vùng chờ + vùng đè vạch từ vạch dừng
  GET  /api/scene/<video>/file/<ten>   ảnh nền / ảnh kiểm tra
  GET  /api/violations                 danh sách vi phạm của phiên hiện tại (mới nhất trước)
  GET  /api/violations/file/<duong_dan> ảnh bằng chứng / CSV
  GET  /api/evaluation/runs         danh sách các lần chạy eval / compare
  GET  /api/evaluation/summary      kết quả eval + compare (?eval=..&compare=..&full=1)
  GET  /api/evaluation/zip/<run>    tải trọn một lần chạy
  GET  /api/evaluation/file/<path>  ảnh / CSV kết quả đánh giá

Chạy: ./run.sh web   (mặc định http://<ip_jetson>:8080)
"""
import argparse
import json
import os
import subprocess
import sys
import threading

import cv2
from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

from src.common import config as config_mod
from src.common.drawing import placeholder_image
from src.common.logger import get_logger
from src.common.video_source import CAMERA_SPEC, list_videos, probe_video
from src.detectors import AVAILABLE_DETECTORS
from src.pipeline.session import MonitorSession
from src.scene import scene_io
from src.scene.zones import derive_zones
from src.trackers import AVAILABLE_TRACKERS

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class SessionManager(object):
    """Giữ tối đa MỘT phiên giám sát tại một thời điểm (GPU chỉ chạy một cặp detector + tracker)."""

    def __init__(self, cfg, logger):
        self.cfg = cfg
        self.logger = logger
        self._lock = threading.Lock()
        self.session = None

    def start(self, source, detector, tracker):
        with self._lock:
            if self.session is not None:
                self.session.stop()
            self.session = MonitorSession(self.cfg, source, detector, tracker, self.logger).start()
            return self.session

    def stop(self):
        with self._lock:
            if self.session is not None:
                self.session.stop()

    def status(self):
        if self.session is None:
            return {"state": "idle"}
        return self.session.status()


class VideoInfoCache(object):
    """Lưu tạm thông tin video theo (đường dẫn, mtime) để không phải mở lại mỗi lần liệt kê."""

    def __init__(self):
        self._cache = {}

    def get(self, path):
        mtime = os.path.getmtime(path)
        cached = self._cache.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
        info = probe_video(path, check_mid=False)
        self._cache[path] = (mtime, info)
        return info


def _unique_path(folder, filename):
    """Tránh ghi đè: nếu đã có file cùng tên thì thêm _1, _2..."""
    stem, ext = os.path.splitext(filename)
    path = os.path.join(folder, filename)
    i = 1
    while os.path.exists(path):
        path = os.path.join(folder, "%s_%d%s" % (stem, i, ext))
        i += 1
    return path


def create_app(cfg):
    logger = get_logger("web", cfg)
    config_mod.ensure_dirs(cfg)
    app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = int(config_mod.get(cfg, "web.max_upload_mb", 4096)) * 1024 * 1024
    # Flask 1.1 mặc định cho trình duyệt giữ file tĩnh 12 giờ -> cập nhật code xong vẫn thấy giao diện cũ.
    # Đặt 0 để trình duyệt luôn hỏi lại server.
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    version = str(config_mod.get(cfg, "project.version", "0"))
    manager = SessionManager(cfg, logger)
    video_cache = VideoInfoCache()
    videos_dir = config_mod.get(cfg, "paths.videos_dir")
    extensions = config_mod.get(cfg, "video.extensions")
    ok, idle_jpeg = cv2.imencode(".jpg", placeholder_image("Chua chay - chon video va bam Bat dau"))
    idle_jpeg = idle_jpeg.tobytes()
    app.extensions["traffic_manager"] = manager

    def error(message, code=400):
        response = jsonify({"ok": False, "error": message})
        response.status_code = code
        return response

    @app.route("/")
    def index():
        # Gắn ?v=<phiên bản> vào đường dẫn JS/CSS để trình duyệt chắc chắn tải bản mới sau mỗi lần cập nhật
        with open(os.path.join(STATIC_DIR, "index.html"), encoding="utf-8") as f:
            html = f.read()
        html = html.replace("/static/app.js", "/static/app.js?v=" + version)
        html = html.replace("/static/style.css", "/static/style.css?v=" + version)
        html = html.replace("/static/scene_editor.js", "/static/scene_editor.js?v=" + version)
        html = html.replace("/static/violations.js", "/static/violations.js?v=" + version)
        html = html.replace("/static/evaluation.js", "/static/evaluation.js?v=" + version)
        html = html.replace("/static/charts.js", "/static/charts.js?v=" + version)
        response = Response(html, content_type="text/html; charset=utf-8")
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return response

    @app.route("/favicon.ico")
    def favicon():
        return Response(status=204)

    @app.route("/api/options")
    def api_options():
        return jsonify({
            "version": config_mod.get(cfg, "project.version", "?"),
            "detectors": config_mod.get(cfg, "detector.options", AVAILABLE_DETECTORS),
            "trackers": config_mod.get(cfg, "tracker.options", AVAILABLE_TRACKERS),
            "default_detector": config_mod.get(cfg, "detector.active", "yolo11n"),
            "default_tracker": config_mod.get(cfg, "tracker.active", "bytetrack"),
            "camera_device": config_mod.get(cfg, "camera.device", "/dev/video0"),
            "camera_present": os.path.exists(config_mod.get(cfg, "camera.device", "/dev/video0")),
            "videos_dir": videos_dir,
        })

    @app.route("/api/videos")
    def api_videos():
        items = []
        for path in list_videos(videos_dir, extensions):
            try:
                info = dict(video_cache.get(path))
            except OSError:
                continue
            info.pop("path", None)
            items.append(info)
        return jsonify({"ok": True, "videos_dir": videos_dir, "videos": items})

    @app.route("/api/upload", methods=["POST"])
    def api_upload():
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return error("Chưa chọn file")
        filename = secure_filename(upload.filename)
        ext = os.path.splitext(filename)[1].lower()
        if ext not in [e.lower() for e in extensions]:
            return error("Đuôi file %s không hỗ trợ (cho phép %s)" % (ext, ", ".join(extensions)))
        os.makedirs(videos_dir, exist_ok=True)
        path = _unique_path(videos_dir, filename)
        upload.save(path)
        info = probe_video(path)
        info.pop("path", None)
        warnings = []
        if not info.get("opened") or not info.get("read_first"):
            warnings.append("OpenCV không đọc được video này. Thử: ./run.sh convert %s" % info["name"])
        elif info.get("is_hevc"):
            warnings.append("Video HEVC: nên chạy ./run.sh check để đo tốc độ, chậm thì ./run.sh convert %s"
                            % info["name"])
        logger.info("Upload %s (%s MB)", info["name"], info.get("size_mb"))
        return jsonify({"ok": True, "video": info, "warnings": warnings})

    @app.route("/api/monitor/start", methods=["POST"])
    def api_start():
        data = request.get_json(silent=True) or {}
        source = str(data.get("source", "")).strip()
        detector = data.get("detector") or config_mod.get(cfg, "detector.active", "yolo11n")
        tracker = data.get("tracker") or config_mod.get(cfg, "tracker.active", "bytetrack")
        if not source:
            return error("Chưa chọn nguồn video")
        if source != CAMERA_SPEC:
            # Chỉ nhận tên file nằm trong videos_dir (không cho đường dẫn tùy ý)
            if os.path.basename(source) != source or not os.path.isfile(os.path.join(videos_dir, source)):
                return error("Không có video %s trong %s" % (source, videos_dir))
        if detector not in AVAILABLE_DETECTORS:
            return error("Detector không hợp lệ: %s" % detector)
        if tracker not in AVAILABLE_TRACKERS:
            return error("Tracker không hợp lệ: %s" % tracker)
        session = manager.start(source, detector, tracker)
        return jsonify({"ok": True, "status": session.status()})

    @app.route("/api/monitor/detector", methods=["POST"])
    def api_set_detector():
        data = request.get_json(silent=True) or {}
        detector = data.get("detector")
        if detector not in AVAILABLE_DETECTORS:
            return error("Detector không hợp lệ: %s" % detector)
        session = manager.session
        if session is None or not session.active:
            return error("Chưa có phiên đang chạy, chọn detector rồi bấm Bắt đầu")
        session.set_detector(detector)
        return jsonify({"ok": True, "status": session.status()})

    @app.route("/api/monitor/stop", methods=["POST"])
    def api_stop():
        manager.stop()
        return jsonify({"ok": True, "status": manager.status()})

    @app.route("/api/monitor/status")
    def api_status():
        return jsonify(manager.status())

    @app.route("/stream.mjpg")
    def stream():
        session = manager.session

        def generate():
            boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
            if session is None:
                yield boundary + idle_jpeg + b"\r\n"
                return
            last_seq = 0
            while True:
                last_seq, jpeg = session.wait_jpeg(last_seq, timeout=1.0)
                if jpeg is not None:
                    yield boundary + jpeg + b"\r\n"
                elif not session.active:
                    break  # phiên đã kết thúc, ảnh cuối vẫn giữ trên trình duyệt

        response = Response(generate(), content_type="multipart/x-mixed-replace; boundary=frame")
        response.headers["Cache-Control"] = "no-cache, no-store"
        return response

    # ------------------------------------------------------------------
    # Hiệu chỉnh cảnh (v0.5)
    # ------------------------------------------------------------------
    calib_procs = {}
    scene_files = ("background.jpg", "confidence.jpg", "overview.jpg", "hough.jpg", "edges.jpg", "lights_heat.jpg")

    def check_video(video):
        if os.path.basename(video) != video or not os.path.isfile(os.path.join(videos_dir, video)):
            return None
        return video

    def read_progress(video):
        path = os.path.join(scene_io.debug_dir(cfg, video), "progress.json")
        progress = None
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    progress = json.load(f)
            except (OSError, ValueError):
                progress = None
        proc = calib_procs.get(video)
        running = proc is not None and proc.poll() is None
        return progress, running

    @app.route("/api/scene/<video>", methods=["GET"])
    def api_scene_get(video):
        if not check_video(video):
            return error("Không có video %s" % video, 404)
        scene = scene_io.load_scene(cfg, video)
        progress, running = read_progress(video)
        folder = scene_io.debug_dir(cfg, video)
        files = [f for f in scene_files if os.path.isfile(os.path.join(folder, f))]
        return jsonify({"ok": True, "exists": scene is not None, "scene": scene, "files": files,
                        "progress": progress, "running": running})

    @app.route("/api/scene/<video>", methods=["POST"])
    def api_scene_save(video):
        if not check_video(video):
            return error("Không có video %s" % video, 404)
        scene = request.get_json(silent=True)
        problems = scene_io.validate_scene(scene)
        if problems:
            return error("; ".join(problems))
        path = scene_io.save_scene(cfg, video, scene, source="edited")
        logger.info("Lưu cảnh đã sửa: %s", path)
        return jsonify({"ok": True, "path": path})

    @app.route("/api/scene/<video>/derive", methods=["POST"])
    def api_scene_derive(video):
        data = request.get_json(silent=True) or {}
        sl = data.get("stop_line")
        if not sl or len(sl.get("p1", [])) != 2 or len(sl.get("p2", [])) != 2:
            return error("Thiếu vạch dừng")
        width, height = float(data.get("width", 0)), float(data.get("height", 0))
        waiting, overlap, depth = derive_zones(sl, int(data.get("approach_side") or 1), width, height,
                                               (cfg.get("scene") or {}).get("zones"), data.get("vehicle_height"))
        if data.get("waiting_depth_px"):  # giữ độ sâu vùng chờ đang dùng
            zcfg = dict((cfg.get("scene") or {}).get("zones") or {})
            zcfg["waiting_depth_ratio"] = float(data["waiting_depth_px"]) / max(height, 1.0)
            waiting, overlap, depth = derive_zones(sl, int(data.get("approach_side") or 1), width, height, zcfg)
        return jsonify({"ok": True, "waiting_zone": waiting, "overlap_zone": overlap, "waiting_depth_px": depth})

    @app.route("/api/scene/<video>/calibrate", methods=["POST"])
    def api_scene_calibrate(video):
        if not check_video(video):
            return error("Không có video %s" % video, 404)
        _, running = read_progress(video)
        if running:
            return error("Đang hiệu chỉnh video này, chờ xong đã")
        data = request.get_json(silent=True) or {}
        folder = scene_io.debug_dir(cfg, video)
        os.makedirs(folder, exist_ok=True)
        progress_file = os.path.join(folder, "progress.json")
        if os.path.isfile(progress_file):
            os.remove(progress_file)
        cmd = [sys.executable, "-m", "src.scene.calibrate", video, "--config", cfg["_config_path"]]
        if data.get("no_track"):
            cmd.append("--no-track")
        if data.get("keep_stop_line"):
            cmd.append("--keep-stop-line")
        env = dict(os.environ, PYTHONPATH=cfg["_project_root"])
        log_file = open(os.path.join(folder, "calibrate.log"), "w")
        calib_procs[video] = subprocess.Popen(cmd, cwd=cfg["_project_root"], env=env,
                                              stdout=log_file, stderr=subprocess.STDOUT)
        logger.info("Bắt đầu hiệu chỉnh cảnh %s: %s", video, " ".join(cmd))
        return jsonify({"ok": True})

    @app.route("/api/scene/<video>/file/<name>")
    def api_scene_file(video, name):
        if not check_video(video) or name not in scene_files + ("calibrate.log",):
            return error("Không có file", 404)
        response = send_from_directory(scene_io.debug_dir(cfg, video), name)
        response.headers["Cache-Control"] = "no-cache, no-store"
        return response

    # ------------------------------------------------------------------
    # Vi phạm (v0.6)
    # ------------------------------------------------------------------
    evidence_dir = config_mod.get(cfg, "violations.evidence_dir") or os.path.join(
        config_mod.get(cfg, "paths.output_dir"), "violations")

    def current_evidence():
        session = manager.session
        pipe = getattr(session, "pipeline", None) if session is not None else None
        return getattr(pipe, "evidence", None) if pipe is not None else None

    @app.route("/api/violations")
    def api_violations():
        evidence = current_evidence()
        if evidence is None:
            return jsonify({"ok": True, "available": False, "violations": [],
                            "message": "Chưa có phiên giám sát"})
        records = list(reversed(evidence.records))[:300]
        counts = {}
        for r in evidence.records:
            counts[r["loai_vi_pham"]] = counts.get(r["loai_vi_pham"], 0) + 1
        pipe = manager.session.pipeline
        enabled = pipe.violation_engine is not None
        reason = None if enabled else ("Video chưa được hiệu chỉnh cảnh (khung cuối trang)"
                                       if not (pipe.scene_rt and pipe.scene_rt.loaded)
                                       else "Cần tracker và cảnh có vạch dừng hoặc vỉa hè")
        return jsonify({"ok": True, "available": True, "enabled": enabled, "reason": reason,
                        "violations": records, "counts": counts,
                        "total": len(evidence.records), "folder": evidence.folder,
                        "csv": "%s/violations.csv" % evidence.rel_prefix if evidence.records else None})

    @app.route("/api/violations/file/<path:rel>")
    def api_violation_file(rel):
        # Chỉ phục vụ file nằm trong evidence_dir (chặn ../)
        full = os.path.realpath(os.path.join(evidence_dir, rel))
        if not full.startswith(os.path.realpath(evidence_dir) + os.sep) or not os.path.isfile(full):
            return error("Không có file", 404)
        if not full.endswith((".jpg", ".csv")):
            return error("Không có file", 404)
        response = send_from_directory(os.path.dirname(full), os.path.basename(full),
                                       as_attachment=full.endswith(".csv"))
        return response

    # ------------------------------------------------------------------
    # Đánh giá (v0.7): đọc kết quả mới nhất của ./run.sh eval và ./run.sh compare
    # ------------------------------------------------------------------
    results_dir = config_mod.get(cfg, "evaluation.results_dir")

    def latest(kind, filename):
        pointer = os.path.join(results_dir, "latest_%s.json" % kind)
        if not os.path.isfile(pointer):
            return None, None
        try:
            with open(pointer, encoding="utf-8") as f:
                run = json.load(f)["run_dir"]
            with open(os.path.join(results_dir, run, filename), encoding="utf-8") as f:
                return json.load(f), run
        except (OSError, ValueError, KeyError):
            return None, None

    def list_runs(prefix):
        if not os.path.isdir(results_dir):
            return []
        return sorted((d for d in os.listdir(results_dir)
                       if d.startswith(prefix) and os.path.isdir(os.path.join(results_dir, d))), reverse=True)

    def read_run(run, filename):
        if not run or os.path.basename(run) != run:
            return None
        try:
            with open(os.path.join(results_dir, run, filename), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    @app.route("/api/evaluation/runs")
    def api_evaluation_runs():
        return jsonify({"ok": True, "eval": list_runs("eval_"), "compare": list_runs("compare_")})

    @app.route("/api/evaluation/summary")
    def api_evaluation():
        # ?eval=<thư mục>&compare=<thư mục>; không truyền thì lấy lần chạy mới nhất. ?full=1 giữ đường PR.
        ev_dir = request.args.get("eval") or (latest("eval", "summary.json")[1])
        cmp_dir = request.args.get("compare") or (latest("compare", "compare.json")[1])
        ev = read_run(ev_dir, "summary.json")
        cmp_ = read_run(cmp_dir, "compare.json")
        if ev and request.args.get("full") != "1":
            for det in ev.get("detectors", {}).values():
                det.pop("pr_curves", None)
        return jsonify({"ok": True, "available": bool(ev or cmp_), "eval": ev, "eval_dir": ev_dir if ev else None,
                        "compare": cmp_, "compare_dir": cmp_dir if cmp_ else None,
                        "message": None if (ev or cmp_) else "Chưa có kết quả: chạy ./run.sh gt-import, ./run.sh eval, ./run.sh compare <video>"})

    @app.route("/api/evaluation/zip/<run>")
    def api_evaluation_zip(run):
        """Tải trọn một lần chạy (CSV + PNG + summary + ảnh lỗi) để đưa vào báo cáo."""
        import io
        import zipfile
        folder = os.path.join(results_dir, run)
        if os.path.basename(run) != run or not os.path.isdir(folder):
            return error("Không có lần chạy %s" % run, 404)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(folder):
                for name in files:
                    full = os.path.join(root, name)
                    zf.write(full, os.path.join(run, os.path.relpath(full, folder)))
        buf.seek(0)
        response = Response(buf.getvalue(), content_type="application/zip")
        response.headers["Content-Disposition"] = "attachment; filename=%s.zip" % run
        return response

    @app.route("/api/evaluation/file/<path:rel>")
    def api_evaluation_file(rel):
        full = os.path.realpath(os.path.join(results_dir, rel))
        if (not full.startswith(os.path.realpath(results_dir) + os.sep) or not os.path.isfile(full)
                or not full.endswith((".png", ".jpg", ".csv"))):
            return error("Không có file", 404)
        response = send_from_directory(os.path.dirname(full), os.path.basename(full),
                                       as_attachment=full.endswith(".csv"))
        response.headers["Cache-Control"] = "no-cache"
        return response

    return app


def main():
    parser = argparse.ArgumentParser(description="Web giám sát ngã tư")
    parser.add_argument("--config", default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()
    cfg = config_mod.load_config(args.config)
    host = args.host or config_mod.get(cfg, "web.host", "0.0.0.0")
    port = args.port or int(config_mod.get(cfg, "web.port", 8080))
    app = create_app(cfg)
    get_logger("web", cfg).info("Web chạy tại http://%s:%d (Ctrl+C để dừng)", host, port)
    # threaded=True: luồng MJPEG không chặn các API khác
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
