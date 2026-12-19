#!/usr/bin/env python3
"""Tự kiểm tra code không cần GPU: tạo video giả, đọc video, chạy phiên giám sát,
gọi các API web bằng Flask test client. Chạy: ./run.sh selftest

Mọi file tạm nằm trong thư mục tạm của hệ thống, không đụng tới data/ và outputs/ thật.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

PASSED, FAILED = [], []


def scene_io_load(cfg, video):
    from src.scene.scene_io import load_scene
    return load_scene(cfg, video)


def check(name, condition, detail=""):
    (PASSED if condition else FAILED).append(name)
    print("  [%s] %s %s" % ("PASS" if condition else "FAIL", name, detail))


def make_fake_video(path, frames=90, size=(640, 360), fps=30):
    """Video giả: một khối màu chạy ngang, đủ để kiểm tra đọc/ghi."""
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        return False
    for i in range(frames):
        img = np.full((size[1], size[0], 3), 60, dtype=np.uint8)
        x = int(i * (size[0] - 60) / max(frames - 1, 1))
        cv2.rectangle(img, (x, 150), (x + 60, 210), (0, 200, 255), -1)
        writer.write(img)
    writer.release()
    return os.path.isfile(path) and os.path.getsize(path) > 0


def make_temp_config(tmp):
    with open(os.path.join(ROOT, "config", "default.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in list(cfg["paths"].keys()):
        cfg["paths"][key] = os.path.join(tmp, key.replace("_dir", ""))
    cfg["monitor"]["realtime_cap"] = False  # chạy nhanh hết video giả
    # Mọi thư mục kết quả của test đều nằm trong thư mục tạm (không đụng outputs/ thật)
    cfg["scene"]["scene_dir"] = os.path.join(tmp, "scene")
    cfg["evaluation"]["results_dir"] = os.path.join(tmp, "evaluation")
    cfg["violations"]["evidence_dir"] = os.path.join(tmp, "violations")
    cfg["paths"]["ground_truth_dir"] = os.path.join(tmp, "ground_truth")
    cfg.setdefault("report", {})["report_dir"] = os.path.join(tmp, "report")
    path = os.path.join(tmp, "test_config.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)
    return path


def main():
    tmp = tempfile.mkdtemp(prefix="traffic_selftest_")
    print("Thư mục tạm:", tmp)
    try:
        from src.common import config as config_mod
        from src.common.video_source import VideoSource, list_videos, probe_video

        print("\n== Config")
        cfg_default = config_mod.load_config()
        check("đọc config/default.yaml", cfg_default.get("web", {}).get("port") == 8080,
              "port=%s" % cfg_default.get("web", {}).get("port"))
        check("đường dẫn model là tuyệt đối",
              os.path.isabs(cfg_default["models"]["yolo11n"]["engine"]),
              cfg_default["models"]["yolo11n"]["engine"])
        cfg_path = make_temp_config(tmp)
        cfg = config_mod.load_config(cfg_path)
        config_mod.ensure_dirs(cfg)
        check("tạo thư mục từ config", os.path.isdir(cfg["paths"]["videos_dir"]))

        print("\n== Video")
        video_path = os.path.join(cfg["paths"]["videos_dir"], "fake_nga_tu.mp4")
        check("tạo video giả", make_fake_video(video_path))
        check("liệt kê video", len(list_videos(cfg["paths"]["videos_dir"])) == 1)
        info = probe_video(video_path)
        check("probe_video", info["opened"] and info["read_first"] and info["width"] == 640,
              "%sx%s %s fps codec=%s frames=%s" % (info.get("width"), info.get("height"), info.get("fps"),
                                                    info.get("codec"), info.get("frame_count")))
        src = VideoSource("fake_nga_tu.mp4", cfg).open()
        count = 0
        while True:
            ok, _ = src.read()
            if not ok:
                break
            count += 1
        src.release()
        check("VideoSource đọc hết video", count >= 85, "%d frame" % count)

        print("\n== Detector giả (thay ultralytics để chạy không cần GPU)")
        from src.detectors.base import BaseDetector, Detection
        from src.detectors.class_map import load_class_map
        from src.pipeline import frame_pipeline

        class FakeDetector(BaseDetector):
            def __init__(self, name):
                super(FakeDetector, self).__init__({})
                self.name, self.backend, self.calls = name, "fake", 0

            def detect(self, frame, conf=None):
                self.calls += 1
                self.last_time_ms = 1.0
                return [Detection(10, 10, 60, 80, 0.9, "xe_may", 3), Detection(100, 100, 250, 200, 0.8, "o_to_con", 2)]

            def info(self):
                return {"name": self.name, "backend": "fake"}

        loaded = []

        def fake_create_detector(name, cfg_):
            loaded.append(name)
            return FakeDetector(name)

        frame_pipeline.create_detector = fake_create_detector
        frame_pipeline.clear_detector_cache()
        cmap = load_class_map(cfg)
        check("ánh xạ COCO -> 4 lớp", cmap == {3: "xe_may", 2: "o_to_con", 7: "xe_tai", 5: "xe_buyt"}, str(cmap))
        pipe = frame_pipeline.FramePipeline(cfg, "yolo11n", "bytetrack")
        pipe.prepare()
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        vis, res = pipe.process(img, {"frame_index": 1, "frame_count": 10, "source": "x"})
        check("pipeline detect + vẽ", len(res["detections"]) == 2 and vis.any() and pipe.last_counts ==
              {"xe_may": 1, "o_to_con": 1})
        pipe.request_detector("yolov8n")
        pipe.process(img, {"frame_index": 2})
        pipe.process(img, {"frame_index": 3})
        pipe.request_detector("yolo11n")
        pipe.process(img, {"frame_index": 4})
        check("nạp sẵn cả 2 detector khi bắt đầu", loaded == ["yolo11n", "yolov8n"], "đã nạp: %s" % loaded)
        check("đổi detector không nạp lại", pipe.detector_name == "yolo11n" and len(loaded) == 2
              and pipe.last_switch_ms is not None, "lần đổi gần nhất %.2f ms" % (pipe.last_switch_ms or -1))

        print("\n== Tracker")
        from src.trackers import create_tracker
        from src.trackers.stats import TrackStats

        def synthetic_scene(i):
            dets = [Detection(50 + 6 * i, 100, 110 + 6 * i, 160, 0.9, "o_to_con", 2)]
            if not (20 <= i < 25):  # xe máy bị che 5 frame
                x = 500 - 5 * i
                dets.append(Detection(x, 200, x + 30, 250, 0.8 if i % 3 else 0.3, "xe_may", 3))
            dets.append(Detection(300, 300, 310, 305, 0.15, "xe_may", 3))  # nhiễu điểm thấp
            return dets

        base_frame = np.random.RandomState(0).randint(0, 255, (400, 700, 3), dtype=np.uint8)
        tracker_names = ["bytetrack"]
        try:
            import deep_sort_realtime  # noqa: F401
            import torch  # noqa: F401
            tracker_names.append("deepsort")
        except ImportError:
            print("  (bỏ qua DeepSORT: thiếu deep_sort_realtime/torch)")
        for name in tracker_names:
            trk = create_tracker(name, cfg, 30)
            stats = TrackStats(10, 30)
            ids = {}
            for i in range(60):
                frm = base_frame.copy()
                for d in synthetic_scene(i):
                    frm[int(d.y1):int(d.y2), int(d.x1):int(d.x2)] = (0, 0, 255) if d.class_name == "o_to_con" else (255, 0, 0)
                tracks = trk.update(synthetic_scene(i), frm)
                stats.update(tracks, i + 1)
                for t in tracks:
                    ids.setdefault(t.class_name, set()).add(t.track_id)
            check("%s giữ ID qua che khuất" % name, {k: len(v) for k, v in ids.items()} == {"o_to_con": 1, "xe_may": 1},
                  str({k: sorted(v) for k, v in ids.items()}))
            check("%s thống kê ID" % name, stats.summary()["unique_ids"] == 2, str(stats.summary()))

        print("\n== Phiên giám sát")
        from src.pipeline.session import MonitorSession
        session = MonitorSession(cfg, "fake_nga_tu.mp4", "yolo11n", "bytetrack").start()
        seq, jpeg = 0, None
        deadline = time.time() + 20
        while session.active and time.time() < deadline:
            seq, data = session.wait_jpeg(seq, timeout=0.5)
            jpeg = data or jpeg
        st = session.status()
        check("phiên chạy hết video", st["state"] == "finished", "state=%s frame=%s fps=%s" % (
            st["state"], st["frame_index"], st["process_fps"]))
        check("có ảnh JPEG", jpeg is not None and jpeg[:2] == b"\xff\xd8")

        print("\n== Web (Flask test client)")
        from src.web.app import create_app
        app = create_app(cfg)
        client = app.test_client()
        r = client.get("/")
        check("GET /", r.status_code == 200 and "Giám sát".encode("utf-8") in r.data)
        check("JS/CSS có ?v=phiên bản, trang không cache", b"/static/app.js?v=" in r.data
              and "no-store" in r.headers.get("Cache-Control", ""))
        for path in ("/static/app.js", "/static/style.css"):
            r = client.get(path)
            check("GET %s" % path, r.status_code == 200)
        r = client.get("/api/options")
        opt = json.loads(r.data.decode("utf-8"))
        check("GET /api/options", r.status_code == 200 and "yolo11n" in opt["detectors"])
        r = client.get("/api/videos")
        vids = json.loads(r.data.decode("utf-8"))
        check("GET /api/videos", r.status_code == 200 and len(vids["videos"]) == 1)

        with open(video_path, "rb") as f:
            payload = {"file": (f, "video upload thu.mp4")}
            r = client.post("/api/upload", data=payload, content_type="multipart/form-data")
        up = json.loads(r.data.decode("utf-8"))
        check("POST /api/upload", r.status_code == 200 and up.get("ok"), up.get("video", {}).get("name", up))
        r = client.post("/api/upload", data={"file": (open(__file__, "rb"), "x.py")},
                        content_type="multipart/form-data")
        check("upload sai đuôi bị từ chối", r.status_code == 400)

        r = client.post("/api/monitor/start", data=json.dumps({"source": "../etc/passwd"}),
                        content_type="application/json")
        check("chặn đường dẫn lạ", r.status_code == 400)
        r = client.post("/api/monitor/start", data=json.dumps(
            {"source": "fake_nga_tu.mp4", "detector": "yolov8n", "tracker": "bytetrack"}),
            content_type="application/json")
        check("POST /api/monitor/start", r.status_code == 200)
        r = client.post("/api/monitor/detector", data=json.dumps({"detector": "yolo11n"}),
                        content_type="application/json")
        check("POST /api/monitor/detector (đổi khi đang chạy)", r.status_code in (200, 400))
        r = client.get("/stream.mjpg")
        first = next(iter(r.response))
        check("GET /stream.mjpg có frame", b"Content-Type: image/jpeg" in first and b"\xff\xd8" in first)
        r.close()
        time.sleep(0.5)
        st = json.loads(client.get("/api/monitor/status").data.decode("utf-8"))
        check("GET /api/monitor/status", st["state"] in ("running", "finished"),
              "state=%s detector=%s tracker=%s" % (st["state"], st["detector"], st["tracker"]))
        check("status có detector_status", st.get("detector_status", {}).get("counts", {}).get("xe_may") == 1,
              str(st.get("detector_status")))
        check("status có tracker_status", st.get("tracker_status", {}).get("unique_ids", 0) >= 2,
              str(st.get("tracker_status")))
        r = client.post("/api/monitor/stop")
        check("POST /api/monitor/stop", r.status_code == 200)
        for path in ("/api/violations", "/api/evaluation/summary"):
            check("GET %s" % path, client.get(path).status_code == 200)

        print("\n== Ground truth bước 1 (predictor giả, không cần yolo11s)")
        import zipfile
        from src.ground_truth.cli import run_extract
        from src.ground_truth.extract_frames import pick_frame_indices
        from src.ground_truth.pre_label import to_yolo_line

        idx = pick_frame_indices(3743, 29.99, 100, 2.0, 1.0)
        check("chọn 100 frame rải đều", len(idx) == 100 and idx[0] == 60 and idx[-1] <= 3743 - 1 - 30,
              "đầu=%d cuối=%d" % (idx[0], idx[-1]))
        check("dòng YOLO chuẩn hóa", to_yolo_line(1, 100, 50, 300, 250, 400, 300) ==
              "1 0.500000 0.500000 0.500000 0.666667")

        def fake_predictor(image_path):
            # coco 3=motorcycle, 2=car, 7=truck, 5=bus, 0=person (phải bị bỏ)
            return [(3, 0.9, 10, 10, 60, 80), (2, 0.8, 100, 100, 250, 200), (7, 0.7, 300, 50, 400, 150),
                    (5, 0.6, 400, 200, 630, 350), (0, 0.9, 5, 5, 20, 40)]

        os.remove(os.path.join(cfg["paths"]["videos_dir"], "video_upload_thu.mp4"))
        result = run_extract(cfg, n_frames=20, predictor=fake_predictor, log=lambda *a: None)
        gt_root = cfg["paths"]["ground_truth_dir"]
        check("cắt đúng 20 ảnh", result["n_images"] == 20, "%d ảnh" % result["n_images"])
        first_img = result["rows"][0]["image"]
        check("tên ảnh <video>_f<frame>.jpg", first_img.startswith("fake_nga_tu_f") and first_img.endswith(".jpg"),
              first_img)
        check("4 lớp, bỏ person", result["totals"] == {"xe_may": 20, "o_to_con": 20, "xe_tai": 20, "xe_buyt": 20},
              str(result["totals"]))
        with zipfile.ZipFile(result["zip"]) as zf:
            names = zf.namelist()
            label = zf.read(first_img.replace(".jpg", ".txt")).decode()
            data_yaml = zf.read("data.yaml").decode()
        check("zip phẳng, có data.yaml + classes.txt", not result["problems"] and "classes.txt" in names
              and all("/" not in n for n in names), "%d file" % len(names))
        check("nhãn đúng id lớp", sorted(int(l.split()[0]) for l in label.strip().splitlines()) == [0, 1, 2, 3])
        check("data.yaml đúng thứ tự lớp", "names: ['xe_may', 'o_to_con', 'xe_tai', 'xe_buyt']" in data_yaml)
        check("có ảnh xem trước + manifest", len(os.listdir(os.path.join(gt_root, "preview"))) == 20
              and os.path.isfile(os.path.join(gt_root, "manifest.csv")))

        print("\n== Hiệu chỉnh cảnh (video ngã tư giả, detector giả)")
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import synthetic_scene as synth
        from src.scene.calibrate import run_calibrate
        from src.scene.runtime import SceneRuntime
        from src.scene.geometry import point_in_polygon
        from src.scene import scene_io
        synth_path = os.path.join(cfg["paths"]["videos_dir"], "synth_nga_tu.mp4")
        synth.make_video(synth_path, seconds=30)
        scene, scene_file = run_calibrate(cfg, "synth_nga_tu.mp4", detector=synth.FakeDetector(), log=lambda *a: None)
        sl = scene["stop_line"]
        y_mid = (sl["p1"][1] + sl["p2"][1]) / 2.0 if sl else -1
        check("tìm vạch dừng (không nhầm vạch qua đường)", sl is not None and abs(y_mid - (synth.STOP_Y + 3)) <= 3
              and sl["p2"][0] - sl["p1"][0] > 400, "y giữa=%.1f, dài=%.0f" % (y_mid, sl["p2"][0] - sl["p1"][0] if sl else 0))
        lb = scene["lights"][scene["main_light"]]["box"] if scene["lights"] else None
        check("tìm đèn đỏ/xanh (bỏ biển đỏ, đèn hậu)", lb is not None and len(scene["lights"]) == 1
              and lb[0] <= 700 <= lb[2] and lb[1] <= 40 and lb[3] >= 62, "đèn: %s" % [l["box"] for l in scene["lights"]])
        check("phía xe tới từ xe thật", scene["approach_side"] is not None and scene["stats"]["stop_line_crossings"] > 0,
              "approach_side=%s, %d lần qua vạch" % (scene["approach_side"], scene["stats"]["stop_line_crossings"]))
        check("vùng chờ phía dưới vạch, vùng đè vạch chứa vạch",
              point_in_polygon((450, synth.STOP_Y + 40), scene["waiting_zone"])
              and point_in_polygon((450, synth.STOP_Y + 3), scene["overlap_zone"])
              and not point_in_polygon((450, synth.STOP_Y - 30), scene["waiting_zone"]))
        lane_x = sorted(round(l["p1"][0]) for l in scene["lanes"])
        check("tìm 2 vạch làn (liền + đứt)", len(scene["lanes"]) == 2 and any(abs(x - 450) <= 3 for x in lane_x),
              "x tại vạch dừng: %s, loại: %s" % (lane_x, [l["type"] for l in scene["lanes"]]))
        sides = sorted(sw["side"] for sw in scene["sidewalks"])
        check("tìm vỉa hè 2 bên bằng biên", sides == ["left", "right"]
              and point_in_polygon((40, 300), scene["sidewalks"][0]["polygon"] if sides else [])
              and not any(point_in_polygon((450, 300), sw["polygon"]) for sw in scene["sidewalks"]), str(sides))
        def curb_ok(scn):
            left = [sw for sw in scn["sidewalks"] if sw["side"] == "left"]
            right = [sw for sw in scn["sidewalks"] if sw["side"] == "right"]
            if not left or not right:
                return False
            y = left[0]["curb"][0][1]
            return (abs(left[0]["curb"][0][0] - synth.curb_left_x(y)) <= 8
                    and abs(right[0]["curb"][0][0] - synth.curb_right_x(y)) <= 8)
        check("mép vỉa hè đúng bó vỉa (có dữ liệu xe)", curb_ok(scene),
              str([[round(v) for v in sw["curb"][0]] for sw in scene["sidewalks"]]))
        scene_nt, _ = run_calibrate(cfg, "synth_nga_tu.mp4", use_tracks=False, log=lambda *a: None)
        check("mép vỉa hè đúng bó vỉa (không có dữ liệu xe)", curb_ok(scene_nt),
              str([[round(v) for v in sw["curb"][0]] for sw in scene_nt["sidewalks"]]))
        scene, _ = run_calibrate(cfg, "synth_nga_tu.mp4", detector=synth.FakeDetector(), log=lambda *a: None)
        rt = SceneRuntime(cfg, "synth_nga_tu.mp4")
        base_img = synth.base_scene(np.random.RandomState(0))
        wrong = 0
        for fi in range(1, 400):
            rt.update(synth.render(fi, base_img))
            expected = "red" if synth.light_is_red(fi) else "green"
            if fi > 20 and (fi % 180) > 10 and rt.main_light_state != expected:
                wrong += 1
        check("đọc trạng thái đèn từng frame", wrong == 0, "%d frame sai" % wrong)

        # (v1.0) Vạch dừng mảnh 2px: chỉ thấy được một mép trên ảnh biên
        thin_path = os.path.join(cfg["paths"]["videos_dir"], "synth_thin.mp4")
        synth.make_video(thin_path, seconds=30, stop_thick=2)
        thin, _ = run_calibrate(cfg, "synth_thin.mp4", detector=synth.FakeDetector(), log=lambda *a: None)
        tsl = thin["stop_line"]
        ty = (tsl["p1"][1] + tsl["p2"][1]) / 2.0 if tsl else -1
        check("v1.0: tìm vạch dừng mảnh 2px", tsl is not None and abs(ty - (synth.STOP_Y + 0.5)) <= 2
              and tsl["p2"][0] - tsl["p1"][0] > 400 and 1.0 <= tsl.get("thickness", 0) <= 3.0,
              "y=%.1f dày=%s mode=%s" % (ty, tsl.get("thickness") if tsl else None, tsl.get("mode") if tsl else None))
        check("v1.0: ảnh nền che xe (vạch không bị cụt)", tsl is not None and tsl["p1"][0] < 240 and tsl["p2"][0] > 660,
              "x %.0f -> %.0f" % (tsl["p1"][0], tsl["p2"][0]) if tsl else "")
        # Giữ vạch kẻ tay: dời vạch rồi hiệu chỉnh lại với keep_stop_line
        manual = dict(thin)
        manual["stop_line"] = dict(tsl, p1=[230.0, 204.0], p2=[670.0, 204.0])
        scene_io.save_scene(cfg, "synth_thin.mp4", manual, source="edited")
        kept, _ = run_calibrate(cfg, "synth_thin.mp4", detector=synth.FakeDetector(), log=lambda *a: None,
                                keep_stop_line=True)
        ksl = kept["stop_line"]
        check("v1.0: --keep-stop-line giữ vạch kẻ tay", ksl["p1"] == [230.0, 204.0] and ksl["p2"] == [670.0, 204.0]
              and ksl.get("mode") == "manual" and kept["stats"]["stop_line_crossings"] > 0,
              "%s %s %s" % (ksl["p1"], ksl["p2"], ksl.get("mode")))
        os.remove(thin_path)
        os.remove(scene_io.scene_path(cfg, "synth_thin.mp4"))

        # (v1.1) Ảnh nền: trung vị trên frame sạch + bản đồ tin cậy
        from src.scene.background import (DEFAULTS as BG_DEFAULTS, estimate_background, median_background,
                                          sample_frames, stratified_indices)
        from src.scene.calibrate import analyse_background
        idx_a = stratified_indices(30, 1199, 40, 0.8, 0)
        check("v1.1: lấy mẫu phân tầng cố định theo seed, phủ đều", idx_a == stratified_indices(30, 1199, 40, 0.8, 0)
              and len(idx_a) == 40 and idx_a[0] < 60 and idx_a[-1] > 1170 and min(np.diff(idx_a)) > 0)
        check("v1.1: calibrate ghi confidence.jpg + thống kê ảnh nền",
              os.path.isfile(os.path.join(scene_io.debug_dir(cfg, "synth_nga_tu.mp4"), "confidence.jpg"))
              and (scene["stats"].get("background") or {}).get("method") == "clean"
              and scene["stats"]["background"].get("detector") is True)
        jam_path = os.path.join(cfg["paths"]["videos_dir"], "synth_ket_xe.mp4")
        truth = synth.make_queue_video(jam_path, seconds=45, jam_seconds=25).astype(np.int16)
        x1, y1, x2, y2 = 250, 160, 690, 260

        def roi_err(img):
            return float(np.abs(img.astype(np.int16) - truth)[y1:y2, x1:x2].mean())
        old_frames, _, _ = sample_frames(jam_path, 60, max_seconds=60)
        old_bg = median_background(old_frames, 60)
        new_bg, new_conf, new_st = estimate_background(jam_path, dict(BG_DEFAULTS, frames=60),
                                                       lambda f, i: synth.queue_boxes(i), log=lambda *a: None)
        mot_bg, mot_conf, _ = estimate_background(jam_path, dict(BG_DEFAULTS, frames=60), None, log=lambda *a: None)
        e_old, e_new, e_mot = roi_err(old_bg), roi_err(new_bg), roi_err(mot_bg)
        check("v1.1: xe đè vạch > 50% thời gian: trung vị cũ hỏng, frame sạch đúng", e_old > 15 and e_new < 8,
              "MAE vùng vạch: cũ %.1f, mới %.1f, chỉ chuyển động %.1f" % (e_old, e_new, e_mot))
        cands = analyse_background(new_bg, cfg["scene"])[4]
        cy = (cands[0]["p1"][1] + cands[0]["p2"][1]) / 2.0 if cands else -1
        check("v1.1: tìm lại được vạch dừng trên ảnh nền mới", cands and abs(cy - (synth.STOP_Y + 3)) <= 3,
              "%d ứng viên, y=%.1f" % (len(cands), cy))
        slot = (slice(synth.STOP_Y - 20, synth.STOP_Y + 30), slice(synth.QUEUE_SLOTS[0] + 10, synth.QUEUE_SLOTS[0] + 70))
        check("v1.1: không có detector thì vùng xe đứng yên bị báo tin cậy thấp",
              float(mot_conf[slot].mean()) < float(new_conf[slot].mean()) and float(new_conf[slot].mean()) > 0.8,
              "tin cậy ô xe: chỉ chuyển động %.2f, có box xe %.2f" % (mot_conf[slot].mean(), new_conf[slot].mean()))
        os.remove(jam_path)

        r = client.get("/api/scene/synth_nga_tu.mp4")
        data = json.loads(r.data.decode("utf-8"))
        check("GET /api/scene/<video>", r.status_code == 200 and data["exists"] and "background.jpg" in data["files"])
        check("GET ảnh nền cảnh", client.get("/api/scene/synth_nga_tu.mp4/file/background.jpg").status_code == 200)
        check("chặn đường dẫn lạ khi lấy file", client.get("/api/scene/synth_nga_tu.mp4/file/..%2Fx").status_code == 404)
        edited = data["scene"]
        edited["stop_line"]["p1"][1] += 10
        edited["stop_line"]["p2"][1] += 10
        r = client.post("/api/scene/synth_nga_tu.mp4/derive", data=json.dumps(dict(edited)), content_type="application/json")
        derived = json.loads(r.data.decode("utf-8"))
        check("tính lại vùng chờ khi dời vạch", r.status_code == 200 and derived["waiting_zone"][0][1] > scene["waiting_zone"][0][1])
        edited.update(waiting_zone=derived["waiting_zone"], overlap_zone=derived["overlap_zone"])
        r = client.post("/api/scene/synth_nga_tu.mp4", data=json.dumps(edited), content_type="application/json")
        saved = scene_io_load(cfg, "synth_nga_tu.mp4")
        check("lưu cảnh sửa tay", r.status_code == 200 and saved["source"] == "edited"
              and abs(saved["stop_line"]["p1"][1] - edited["stop_line"]["p1"][1]) < 1e-6)
        bad = dict(edited, waiting_zone=[[1, 2]])
        r = client.post("/api/scene/synth_nga_tu.mp4", data=json.dumps(bad), content_type="application/json")
        check("từ chối cảnh sai định dạng", r.status_code == 400)

        print("\n== Vi phạm (pipeline đầy đủ trên video giả)")
        from src.common.video_source import VideoSource
        # Phần trên đã dời vạch dừng để test trình sửa -> hiệu chỉnh lại để có cảnh tự động đúng
        run_calibrate(cfg, "synth_nga_tu.mp4", detector=synth.FakeDetector(), log=lambda *a: None)
        frame_pipeline.create_detector = lambda name, c: synth.FakeDetector()
        frame_pipeline.clear_detector_cache()
        cfg_v = dict(cfg, detector=dict(cfg["detector"], preload_all=False))
        src_v = VideoSource("synth_nga_tu.mp4", cfg_v).open()
        pipe_v = frame_pipeline.FramePipeline(cfg_v, "yolo11n", "bytetrack", fps=src_v.fps)
        pipe_v.prepare(src_v.name)
        names_by_track, found = {}, []
        while True:
            ok, frm = src_v.read()
            if not ok:
                break
            _, res = pipe_v.process(frm, {"frame_index": src_v.position, "frame_count": src_v.frame_count,
                                          "source": src_v.name})
            truth = synth.vehicle_boxes(src_v.position, with_names=True)
            for t in res["tracks"]:
                for b in truth:
                    if abs(b[0] - t.x1) < 3 and abs(b[3] - t.y2) < 3:
                        names_by_track.setdefault(t.track_id, b[5])
            for v in res["violations"]:
                found.append((v["loai_vi_pham"], v["track_id"]))
        src_v.release()
        got = sorted((vt, names_by_track.get(tid, "?")) for vt, tid in found)
        expected = sorted([("vuot_den_do", "vuot_do"), ("de_vach", "de_vach"), ("len_via_he", "via_he")])
        check("bắt đúng 3 vi phạm, không báo nhầm", got == expected, "được: %s" % got)
        check("xe đỗ sẵn trên vỉa hè không bị tính", not any(n == "do_via_he" for _, n in got))
        ev = pipe_v.evidence
        with open(ev.csv_path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        check("CSV đủ dòng + cột", len(rows) == 3 and rows[0]["ten_vi_pham"] and rows[0]["thoi_diem_video"]
              and rows[0]["ten_loai_xe"], "%d dòng" % len(rows))
        check("có ảnh xe + ảnh toàn cảnh", all(os.path.isfile(os.path.join(ev.folder, r[k]))
                                              for r in rows for k in ("anh_xe", "anh_toan_canh")))
        red_rows = [r for r in rows if r["loai_vi_pham"] == "vuot_den_do"]
        check("vượt đỏ ghi đúng màu đèn", red_rows and red_rows[0]["trang_thai_den"] == "red")

        frame_pipeline.clear_detector_cache()  # detector giả đếm frame: phiên web cần detector mới
        r = client.post("/api/monitor/start", data=json.dumps({"source": "synth_nga_tu.mp4", "detector": "yolo11n",
                                                                "tracker": "bytetrack"}), content_type="application/json")
        deadline = time.time() + 120
        while time.time() < deadline:
            st = json.loads(client.get("/api/monitor/status").data.decode("utf-8"))
            if st["state"] in ("finished", "error", "stopped"):
                break
            time.sleep(0.3)
        vdata = json.loads(client.get("/api/violations").data.decode("utf-8"))
        check("web: phiên giám sát ghi 3 vi phạm", vdata.get("total") == 3 and vdata.get("enabled"),
              "state=%s total=%s enabled=%s reason=%s %s" % (st["state"], vdata.get("total"), vdata.get("enabled"),
                                                            vdata.get("reason"), st.get("error") or ""))
        if vdata.get("violations"):
            first = vdata["violations"][0]
            check("web: tải ảnh bằng chứng + CSV",
                  client.get("/api/violations/file/" + first["crop_url"]).status_code == 200
                  and client.get("/api/violations/file/" + vdata["csv"]).status_code == 200)
        check("web: chặn đường dẫn ngoài thư mục bằng chứng",
              client.get("/api/violations/file/../../etc/passwd").status_code == 404)

        print("\n== Ground truth bước 2 + đánh giá + so sánh")
        import fake_roboflow
        from src.ground_truth.cli import run_extract
        from src.ground_truth.import_roboflow import ImportError_, import_export, original_stem
        from src.evaluation.evaluate import run_eval
        from src.evaluation.compare import run_compare
        check("tách tên gốc từ tên Roboflow", original_stem("video_moi_f000060_jpg.rf.3f2a9c.jpg") == "video_moi_f000060")
        for f in os.listdir(cfg["paths"]["videos_dir"]):
            if f != "synth_nga_tu.mp4":
                os.remove(os.path.join(cfg["paths"]["videos_dir"], f))
        ext = run_extract(cfg, n_frames=30, skip_prelabel=True, log=lambda *a: None)
        frames_dir = os.path.join(cfg["paths"]["ground_truth_dir"], "frames")
        truth = {r["image"]: [(b[4], b[0], b[1], b[2], b[3]) for b in synth.vehicle_boxes(r["frame_index"] + 1)]
                 for r in ext["rows"]}
        export_zip = fake_roboflow.make_export(os.path.join(tmp, "export.zip"), frames_dir, truth)
        ok_imp, gt_dir = import_export(cfg, export_zip, log=lambda *a: None)
        some = sorted(os.listdir(os.path.join(gt_dir, "labels")))[5]
        first_cls = sorted({int(l.split()[0]) for l in open(os.path.join(gt_dir, "labels", some)) if l.strip()})
        expect_cls = sorted({["xe_may", "o_to_con", "xe_tai", "xe_buyt"].index(b[0]) for b in truth[some.replace(".txt", ".jpg")]})
        check("gt-import: gộp split, ánh xạ lớp theo tên", ok_imp and len(os.listdir(os.path.join(gt_dir, "images"))) == 30
              and first_cls == expect_cls, "lớp %s / mong đợi %s" % (first_cls, expect_cls))
        for mode in ("stretch", "letterbox"):  # Roboflow quên xóa Resize (512x512): nhãn phải về đúng ảnh gốc
            rz = fake_roboflow.make_export(os.path.join(tmp, "rz_%s.zip" % mode), frames_dir, truth, resize=mode)
            ok_rz, gt_rz = import_export(cfg, rz, log=lambda *a: None)
            name0 = sorted(truth)[7]
            got = [l.split() for l in open(os.path.join(gt_rz, "labels", name0.replace(".jpg", ".txt"))) if l.strip()]
            img0 = cv2.imread(os.path.join(gt_rz, "images", name0))
            h0, w0 = img0.shape[:2]
            exp_boxes = sorted([(max(0, b[1]) + min(w0, b[3])) / 2 / w0 for b in truth[name0]
                                if min(w0, b[3]) - max(0, b[1]) >= 2 and min(h0, b[4]) - max(0, b[2]) >= 2])
            got_cx = sorted(float(g[1]) for g in got)
            err = max(abs(a - b) for a, b in zip(exp_boxes, got_cx)) if got_cx and len(got_cx) == len(exp_boxes) else 1
            check("gt-import: Roboflow resize %s 512x512 -> nhãn về ảnh gốc" % mode,
                  ok_rz and (w0, h0) == (886, 390) and err < 0.01, "ảnh %dx%d, sai lệch cx %.4f" % (w0, h0, err))
        ok_imp, gt_dir = import_export(cfg, export_zip, log=lambda *a: None)  # nhập lại bản không resize cho phần sau
        bad_zip = fake_roboflow.make_export(os.path.join(tmp, "bad.zip"), frames_dir, truth, with_labels=False)
        try:
            import_export(cfg, bad_zip, log=lambda *a: None)
            check("gt-import từ chối zip không có nhãn", False)
        except ImportError_:
            check("gt-import từ chối zip không có nhãn", True)
        classes4 = ["xe_may", "o_to_con", "xe_tai", "xe_buyt"]

        def perfect(name, paths):
            return ({im: [(classes4.index(c), 0.9, [x1, y1, x2, y2]) for c, x1, y1, x2, y2 in truth[im]] for im in paths},
                    {"backend": "fake", "detect_ms_mean": 1.0, "detect_ms_p95": 1.0, "fps_detect": 1000.0})

        def half_missing(name, paths):
            preds, timing = perfect(name, paths)
            return {im: p[::2] for im, p in preds.items()}, timing

        summ, ev_dir = run_eval(cfg, ["yolo11n", "yolov8n"], log=lambda *a: None,
                                predict_fn=lambda n, p: perfect(n, p) if n == "yolo11n" else half_missing(n, p))
        o1, o2 = summ["detectors"]["yolo11n"]["overall"], summ["detectors"]["yolov8n"]["overall"]
        check("eval: detector hoàn hảo P=R=1, mAP50 >= 0.99", o1["precision"] == 1 and o1["recall"] == 1 and o1["map50"] >= 0.99,
              "mAP50 %.3f" % o1["map50"])
        kept = sum((len(v) + 1) // 2 for v in truth.values())  # p[::2] giữ làm tròn lên một nửa mỗi ảnh
        check("eval: bỏ sót một nửa -> recall đúng, precision 1", abs(o2["recall"] - kept / float(o2["n_gt"])) < 0.02
              and o2["precision"] == 1, "R %.3f (mong đợi %.3f) P %.3f" % (o2["recall"], kept / float(o2["n_gt"]), o2["precision"]))
        check("eval: có CSV + biểu đồ + ảnh lỗi", {"detectors_overall.csv", "per_class.csv"} <= set(summ["files"])
              and os.path.isdir(os.path.join(ev_dir, "errors", "yolov8n")))
        cmp_res, cmp_dir = run_compare(cfg, "synth_nga_tu.mp4", trackers=["bytetrack"], max_frames=200,
                                       log=lambda *a: None, detector_factory=lambda n: synth.FakeDetector())
        check("compare: 2 detector x tracker, có CSV", len(cmp_res["rows"]) == 2
              and os.path.isfile(os.path.join(cmp_dir, "compare.csv")), str([r["unique_ids"] for r in cmp_res["rows"]]))
        r = client.get("/api/evaluation/summary")
        evd = json.loads(r.data.decode("utf-8"))
        check("web: /api/evaluation/summary có eval + compare", evd["available"] and evd["eval"] and evd["compare"])
        runs = json.loads(client.get("/api/evaluation/runs").data.decode("utf-8"))
        check("web: danh sách lần chạy eval/compare", runs["eval"] and runs["compare"])
        full = json.loads(client.get("/api/evaluation/summary?full=1&eval=%s" % runs["eval"][0]).data.decode("utf-8"))
        check("web: summary đầy đủ có đường PR", bool(full["eval"]["detectors"]["yolo11n"].get("pr_curves")))
        rz = client.get("/api/evaluation/zip/%s" % runs["eval"][0])
        check("web: tải zip một lần chạy", rz.status_code == 200 and rz.data[:2] == b"PK"
              and client.get("/api/evaluation/zip/..%2F..").status_code == 404)
        check("web: favicon không lỗi 404", client.get("/favicon.ico").status_code == 204)
        for js in ("charts.js", "evaluation.js"):
            check("GET /static/%s" % js, client.get("/static/" + js).status_code == 200)
        check("web: tải CSV đánh giá", client.get("/api/evaluation/file/%s/detectors_overall.csv" % evd["eval_dir"]).status_code == 200
              and client.get("/api/evaluation/file/../../etc/passwd").status_code == 404)

        print("\n== (v1.0) process, report, profile tracker")
        from src.pipeline.process import run_process
        from src.report.build_report import build_report
        from src.trackers.bench import format_profile
        frame_pipeline.clear_detector_cache()
        ps = run_process(cfg, "synth_nga_tu.mp4", "yolo11n", "bytetrack", log=lambda *a: None,
                         detector_obj=synth.FakeDetector(), print_violations=False)
        check("run_process: trả về tổng kết, đủ 3 vi phạm", ps["frames"] > 500 and ps["fps_pipeline"] > 0
              and ps["violations"] == {"vuot_den_do": 1, "de_vach": 1, "len_via_he": 1}, str(ps["violations"]))
        frame_pipeline.clear_detector_cache()
        rep, md_path = build_report(cfg, compare_frames=120, log=lambda *a: None,
                                    detector_factory=lambda n: synth.FakeDetector())
        md = open(md_path, encoding="utf-8").read()
        check("report: ghi .md + .json", os.path.isfile(md_path) and os.path.isfile(md_path[:-3] + ".json"))
        check("report: đủ các mục", md.startswith("# Báo cáo traffic_monitor v1.0") and all(h in md for h in ("## 1. Môi trường", "## 2. Video", "## 3. Đánh giá",
                                                           "## 4. So sánh", "## 5. Chạy trọn video")))
        check("report: có số eval + compare + process", "mAP50" in md and "yolov8n | deepsort" in md
              and "đỏ 1 / đè vạch 1 / vỉa hè 1" in md and len(rep["videos"][0]["compare"]["rows"]) == 4)
        import cProfile
        prof = cProfile.Profile()
        prof.enable()
        sorted(np.random.rand(1000).tolist())
        prof.disable()
        check("bench-track --profile: in được bảng cProfile", "cumulative" in format_profile(prof, 5))

        print("\n== check_env.py (chế độ nhanh)")
        proc = subprocess.run([sys.executable, os.path.join(ROOT, "check_env.py"), "--config", cfg_path,
                               "--skip-libs"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = proc.stdout.decode("utf-8", "ignore")
        check("check_env.py chạy hết", "Tổng kết" in out and "Traceback" not in out,
              "exit=%d" % proc.returncode)
        if "Traceback" in out:
            print(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\nKết quả selftest: %d PASS, %d FAIL" % (len(PASSED), len(FAILED)))
    if FAILED:
        print("FAIL:", ", ".join(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
