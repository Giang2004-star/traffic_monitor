"""Hiệu chỉnh cảnh tự động: ./run.sh calibrate <video> [--no-track] [--track-seconds 60]

Các bước (ghi tiến độ vào outputs/scene/<video>/progress.json để web theo dõi):
  1. Ảnh nền xóa xe (v1.1): lấy mẫu phân tầng cả video, bỏ vùng chuyển động + box xe, trung vị trên các frame
     sạch, kèm bản đồ tin cậy (xem src/scene/background.py).
  2. Canny (ngưỡng tự tính) + Hough trên ảnh nền -> ứng viên vạch dừng.
  3. Tìm đèn: chỗ lúc đỏ lúc xanh theo thời gian (HSV).
  4. Chạy detector + ByteTrack một đoạn video: lấy điểm tiếp đất của xe, đếm xe đi qua từng ứng
     viên vạch dừng (chọn vạch có nhiều xe qua nhất), suy ra phía xe đi tới, ghi màu các đèn lúc
     xe qua vạch -> CHỐT ĐÈN CHÍNH = đèn có tỉ lệ "xanh" cao nhất lúc xe qua.
  5. Làn đường + vỉa hè bằng biên (dùng thêm vùng xe chạy để chọn mép vỉa hè).
  6. Vùng chờ + vùng đè vạch từ vạch dừng.
  7. Lưu outputs/scene/<video>.json và ảnh kiểm tra trong outputs/scene/<video>/.
Kết quả sai thì sửa bằng kéo thả trên web (tab Giám sát -> Hiệu chỉnh cảnh).
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

from src.common import config as config_mod
from src.common.video_source import resolve_source
from src.scene import scene_io
from src.scene.background import (background_config, confidence_image, estimate_background, line_confidence,
                                  sample_frames)
from src.scene.edges import auto_canny, draw_segments, hough_segments, preprocess
from src.scene.geometry import signed_distance, unit_normal
from src.scene.lanes import find_lane_lines
from src.scene.overlay import draw_scene
from src.scene.sidewalk import find_sidewalks
from src.scene.stop_line import find_stop_lines
from src.scene.traffic_light import LightReader, search_lights
from src.scene.zones import derive_zones


class Progress(object):
    def __init__(self, path, log=print):
        self.path = path
        self.log = log
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def __call__(self, percent, message, done=False, error=None):
        self.log("[%3d%%] %s" % (percent, message))
        data = {"percent": percent, "message": message, "done": done, "error": error,
                "time": time.strftime("%H:%M:%S")}
        with open(self.path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(self.path + ".tmp", self.path)


def _track_pass(cfg, video_path, seconds, detector, readers, log=print):
    """Chạy detector + ByteTrack. Trả về (quỹ đạo theo track, trạng thái đèn theo frame)."""
    from src.trackers.bytetrack import ByteTracker
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    max_frames = int(seconds * fps)
    tracker = ByteTracker(cfg, fps)
    trajectories, light_log = {}, []
    frame_idx = 0
    t0 = time.time()
    while frame_idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        dets = detector.detect(frame, conf=tracker.detector_conf)
        for t in tracker.update(dets, frame):
            trajectories.setdefault(t.track_id, []).append(
                (frame_idx, (t.x1 + t.x2) / 2.0, t.y2, t.y2 - t.y1))
        states = {}
        for lid, r in readers.items():
            stable = r.read(frame)
            # Dùng màu đọc ở chính frame này nếu rõ ràng (bộ lọc ổn định trễ vài frame lúc đổi đèn)
            states[lid] = r.raw if r.raw in ("red", "yellow", "green") else stable
        light_log.append(states)
        if frame_idx % 300 == 0:
            log("      tracking %d/%d frame (%.1f fps)" % (frame_idx, max_frames, frame_idx / (time.time() - t0)))
    cap.release()
    return trajectories, light_log


def _detect_fn(detector, conf):
    """Hàm lấy box xe cho một frame mẫu bất kỳ (frame không liên tiếp)."""
    at = getattr(detector, "detect_at", None)  # detector giả của selftest cần biết số thứ tự frame
    if at is not None:
        return lambda frame, idx: at(frame, idx, conf)
    return lambda frame, idx: detector.detect(frame, conf=conf)


def analyse_background(bg, scfg):
    """Biên + Hough + ứng viên vạch dừng trên một ảnh nền. Trả (gray_raw, edges, canny_thr, segments, cands)."""
    ecfg = scfg.get("edges") or {}
    slcfg = scfg.get("stop_line") or {}
    height, width = bg.shape[:2]
    gray_edge = preprocess(bg, int(ecfg.get("blur", 5)))
    gray_raw = cv2.GaussianBlur(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    edges, canny_thr = auto_canny(gray_edge, float(ecfg.get("canny_sigma", 0.33)))
    segments = hough_segments(edges, ecfg.get("hough_threshold", 40), max(15, 0.04 * width),
                              ecfg.get("max_line_gap", 10))
    # Vạch dừng: ảnh biên riêng, làm mờ nhẹ hơn (vạch mảnh 2-3 px bị mờ 5x5 làm dính hai mép)
    gray_fine = preprocess(bg, int(slcfg.get("blur", 3)))
    edges_fine, _ = auto_canny(gray_fine, float(ecfg.get("canny_sigma", 0.33)))
    segments_fine = hough_segments(edges_fine, ecfg.get("hough_threshold", 40), max(15, 0.04 * width),
                                   ecfg.get("max_line_gap", 10))
    cands = find_stop_lines(gray_raw, segments_fine, width, height, slcfg)
    return gray_raw, edges, canny_thr, segments, cands


def _crossings(trajectories, line, min_move=2.0):
    """Các lần điểm tiếp đất đi qua đường thẳng line (trong phạm vi hai đầu vạch, nới 15%)."""
    p1, p2 = line["p1"], line["p2"]
    d = np.asarray(p2, dtype=float) - np.asarray(p1, dtype=float)
    length = float(np.hypot(*d)) or 1.0
    events = []
    for tid, pts in trajectories.items():
        prev = None
        for frame_idx, x, y, h in pts:
            s = signed_distance((x, y), p1, p2)
            u = float(np.dot(np.array([x, y]) - np.asarray(p1), d)) / length / length
            if prev is not None and -0.15 <= u <= 1.15 and prev[0] * s < 0 and abs(prev[0] - s) >= min_move:
                events.append({"track": tid, "frame": frame_idx, "side_before": 1 if prev[0] > 0 else -1, "h": h})
            prev = (s, frame_idx)
    return events


def run_calibrate(cfg, video_name, detector=None, use_tracks=True, track_seconds=None, log=print,
                  keep_stop_line=False):
    scfg = cfg.get("scene") or {}
    is_camera, video_path = resolve_source(video_name, cfg)
    if is_camera or not os.path.isfile(video_path):
        raise IOError("Không tìm thấy video %s" % video_name)
    out_dir = scene_io.debug_dir(cfg, video_name)
    os.makedirs(out_dir, exist_ok=True)
    progress = Progress(os.path.join(out_dir, "progress.json"), log)
    notes = []

    # 1. Mẫu frame cho tìm đèn + ảnh nền xóa xe
    light_cfg = scfg.get("traffic_light") or {}
    bcfg = background_config(scfg)
    progress(5, "Lấy mẫu frame tìm đèn")
    frames, _, fps = sample_frames(video_path, int(light_cfg.get("sample_frames", 200)),
                                   max_seconds=float(light_cfg.get("search_seconds", 60)))
    if not frames:
        raise IOError("Không đọc được frame nào từ %s" % video_path)
    if use_tracks and detector is None:
        try:
            from src.detectors import create_detector
            detector = create_detector((scfg.get("calibrate") or {}).get("detector")
                                       or config_mod.get(cfg, "detector.active", "yolo11n"), cfg)
        except Exception as exc:
            notes.append("Bỏ qua bước tracking: không nạp được detector: %s: %s" % (type(exc).__name__, exc))
            log("      " + notes[-1])
    use_det = detector is not None and use_tracks and bcfg.get("use_detector", True)
    progress(10, "Ước lượng ảnh nền: trung vị trên frame sạch (%s)" %
             ("chuyển động + box xe" if use_det else "chỉ chuyển động"))
    background, confidence, bg_stats = estimate_background(
        video_path, bcfg, _detect_fn(detector, float(bcfg.get("detector_conf", 0.2))) if use_det else None, log=log)
    height, width = background.shape[:2]
    cv2.imwrite(scene_io.background_path(cfg, video_name), background)
    cv2.imwrite(os.path.join(out_dir, "confidence.jpg"),
                confidence_image(background, confidence, float(bcfg.get("low_confidence", 0.5))))
    if bg_stats.get("method") == "clean" and not bg_stats.get("detector"):
        notes.append("Ảnh nền chỉ dùng chuyển động (không có detector): xe đứng yên rất lâu có thể còn trên ảnh nền")
    if bg_stats.get("low_confidence_ratio", 0) > 0.1:
        notes.append("%.0f%% ảnh nền có độ tin cậy thấp (ít frame sạch) - xem confidence.jpg" %
                     (100 * bg_stats["low_confidence_ratio"]))

    # 2. Biên + Hough + ứng viên vạch dừng
    progress(20, "Phát hiện biên (Canny) + Hough")
    gray_raw, edges, canny_thr, segments, stop_cands = analyse_background(background, scfg)
    log("      Canny %s, %d đoạn Hough, %d ứng viên vạch dừng" % (canny_thr, len(segments), len(stop_cands)))

    # 3. Tìm đèn
    progress(35, "Tìm đèn giao thông theo thời gian (%d frame)" % len(frames))
    lights, heat = search_lights(frames, (0, 0, width, height), light_cfg)
    del frames
    log("      %d đèn ứng viên" % len(lights))
    if not lights:
        notes.append("Không tìm thấy đèn: video có thể chưa đủ một chu kỳ đỏ/xanh, hoặc đèn quá nhỏ/lóa")

    # 4. Tracking: chọn vạch dừng, phía xe tới, đèn chính
    trajectories, light_log = {}, []
    if use_tracks and detector is not None:
        progress(45, "Chạy detector + ByteTrack để lấy hướng xe và chốt đèn chính")
        try:
            readers = {l["id"]: LightReader(l["box"], light_cfg) for l in lights}
            seconds = float(track_seconds or (scfg.get("calibrate") or {}).get("track_seconds", 60))
            trajectories, light_log = _track_pass(cfg, video_path, seconds, detector, readers, log)
        except Exception as exc:
            notes.append("Bỏ qua bước tracking: %s: %s" % (type(exc).__name__, exc))
            log("      " + notes[-1])
    cv2.imwrite(os.path.join(out_dir, "edges.jpg"), edges)

    # Giữ vạch dừng đã kẻ / sửa tay (vd. thuật toán không tìm được) để đếm xe qua vạch và chốt đèn chính
    old_approach = None
    if keep_stop_line:
        old = scene_io.load_scene(cfg, video_name)
        old_approach = (old or {}).get("approach_side")
        if old and old.get("stop_line"):
            kept = dict(old["stop_line"], mode="manual", score=1.0, fill=old["stop_line"].get("fill", 1.0))
            kept.setdefault("thickness", 3.0)
            kept["length"] = float(np.hypot(kept["p2"][0] - kept["p1"][0], kept["p2"][1] - kept["p1"][1]))
            stop_cands = [kept]
            notes.append("Dùng vạch dừng đã kẻ tay (--keep-stop-line)")
        else:
            notes.append("--keep-stop-line: chưa có vạch dừng trong cảnh cũ, dùng vạch tìm tự động")

    stop_line, approach_side, events = None, None, []
    if stop_cands:
        for cand in stop_cands:
            cand["crossings"] = len(_crossings(trajectories, cand)) if trajectories else 0
        if trajectories and max(c["crossings"] for c in stop_cands) > 0:
            stop_cands.sort(key=lambda c: (-c["crossings"], -c["score"]))
        stop_line = dict(stop_cands[0])
        events = _crossings(trajectories, stop_line) if trajectories else []
        if events:
            approach_side = 1 if sum(e["side_before"] for e in events) >= 0 else -1
    else:
        notes.append("Không tìm thấy vạch dừng: hãy kéo thả vạch trên web")
    if stop_line is not None:
        stop_line["bg_confidence"] = line_confidence(confidence, stop_line["p1"], stop_line["p2"])
        if stop_line["bg_confidence"] is not None and stop_line["bg_confidence"] < float(bcfg.get("low_confidence", 0.5)):
            notes.append("Vạch dừng nằm ở vùng ảnh nền kém tin cậy (%.2f): kiểm tra lại trên web" %
                         stop_line["bg_confidence"])

    approach_from = (scfg.get("calibrate") or {}).get("approach_from", "auto")
    if stop_line is not None and approach_side is None and old_approach:
        approach_side = int(old_approach)  # không có xe qua vạch: giữ phía xe tới đã chọn trên web
    if stop_line is not None and approach_side is None:
        # Không có dữ liệu xe: GIẢ ĐỊNH xe đi tới từ phía dưới ảnh (camera đặt sau dòng xe)
        normal = unit_normal(stop_line["p1"], stop_line["p2"])
        want_down = approach_from != "top"
        approach_side = 1 if (normal[1] > 0) == want_down else -1
        notes.append("Phía xe tới lấy theo giả định (%s), chưa có dữ liệu xe đi qua vạch" %
                     ("dưới" if want_down else "trên"))

    # Đèn chính = đèn "xanh" nhiều nhất lúc xe đi qua vạch dừng
    main_light = lights[0]["id"] if lights else None
    if lights and events and light_log:
        for light in lights:
            states = [light_log[e["frame"] - 1].get(light["id"], "unknown")
                      for e in events if 0 < e["frame"] <= len(light_log)]
            known = [s for s in states if s in ("red", "yellow", "green")]
            light["crossings_known"] = len(known)
            light["green_ratio"] = round(sum(s == "green" for s in known) / float(len(known)), 3) if known else 0.0
        ranked = [l for l in lights if l.get("crossings_known", 0) >= 3]
        if ranked:
            main_light = max(ranked, key=lambda l: (l["green_ratio"], l["crossings_known"]))["id"]
        else:
            notes.append("Ít xe qua vạch khi đọc được đèn: đèn chính chọn theo điểm tìm đèn")

    # 5. Làn đường + vỉa hè (phía xe đi tới)
    progress(80, "Tìm làn đường và vỉa hè bằng biên")
    lanes, sidewalks = [], []
    if stop_line is not None:
        normal = unit_normal(stop_line["p1"], stop_line["p2"]) * approach_side
        y_line_far = max(stop_line["p1"][1], stop_line["p2"][1]) if normal[1] > 0 else min(
            stop_line["p1"][1], stop_line["p2"][1])
        margin = stop_line.get("thickness", 6) + 2
        y_top, y_bottom = (y_line_far + margin, height - 1) if normal[1] > 0 else (0, y_line_far - margin)
    else:
        y_top, y_bottom = height * 0.5, height - 1
    # Mặt đường = điểm tiếp đất của xe ĐÃ ĐI QUA vạch dừng (xe chạy thật trên đường). Không dùng mọi xe vì
    # xe đỗ trên vỉa hè / xe leo vỉa hè sẽ kéo "rìa mặt đường" lấn vào vỉa hè.
    through = {e["track"] for e in events}
    ground = [(x, y) for tid, pts in trajectories.items() if tid in through for _, x, y, _ in pts]
    if len(ground) < 30:  # ít xe qua vạch: dùng xe có di chuyển rõ (bỏ xe đứng yên)
        ground = [(x, y) for pts in trajectories.values()
                  if len(pts) > 1 and np.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2]) > 40
                  for _, x, y, _ in pts]
    # Lượt Hough riêng cho vạch làn: khe hở lớn để nối các đoạn vạch đứt thành một đường
    lcfg = scfg.get("lanes") or {}
    lane_segments = hough_segments(edges, lcfg.get("hough_threshold", 25), max(12, 0.05 * height),
                                   max(20, float(lcfg.get("max_gap_ratio", 0.12)) * height))
    lanes = find_lane_lines(gray_raw, lane_segments, width, height, y_top, y_bottom, lcfg)
    sidewalks, sw_notes = find_sidewalks(segments, width, height, y_top, y_bottom, scfg.get("sidewalk"),
                                         ground if ground else None, lanes)
    notes += sw_notes

    # 6. Vùng chờ + vùng đè vạch
    waiting = overlap = None
    depth = None
    if stop_line is not None:
        near_h = [e["h"] for e in events]
        vehicle_h = float(np.median(near_h)) if near_h else None
        waiting, overlap, depth = derive_zones(stop_line, approach_side, width, height, scfg.get("zones"), vehicle_h)

    scene = {
        "video": os.path.basename(video_path), "width": width, "height": height, "fps": fps, "source": "auto",
        "approach_side": approach_side, "stop_line": stop_line, "stop_line_candidates": stop_cands[:5],
        "waiting_zone": waiting, "waiting_depth_px": depth, "overlap_zone": overlap,
        "lanes": lanes, "sidewalks": sidewalks, "lights": lights, "main_light": main_light,
        "stats": {"canny_thresholds": list(canny_thr), "hough_segments": len(segments),
                  "tracks": len(trajectories), "stop_line_crossings": len(events), "background": bg_stats},
        "notes": notes,
    }
    path = scene_io.save_scene(cfg, video_name, scene, source="auto")

    # 7. Ảnh kiểm tra
    hough_img = draw_segments(background, segments, (0, 0, 255), 1)
    for c in stop_cands[:5]:
        cv2.line(hough_img, tuple(int(v) for v in c["p1"]), tuple(int(v) for v in c["p2"]), (0, 255, 255), 2)
    cv2.imwrite(os.path.join(out_dir, "hough.jpg"), hough_img)
    cv2.imwrite(os.path.join(out_dir, "lights_heat.jpg"),
                np.hstack([cv2.applyColorMap(heat[c], cv2.COLORMAP_JET) for c in ("red", "yellow", "green")]))
    cv2.imwrite(os.path.join(out_dir, "overview.jpg"), draw_scene(background.copy(), scene, alpha=0.35))
    progress(100, "Xong: %s" % path, done=True)
    return scene, path


def summarize(scene, log=print):
    sl = scene.get("stop_line")
    log("")
    log("Vạch dừng   : %s" % ("KHÔNG TÌM THẤY" if not sl else "(%.0f,%.0f)-(%.0f,%.0f), dày %.1f px, liền %.0f%%, %s xe qua [%s]" % (
        sl["p1"][0], sl["p1"][1], sl["p2"][0], sl["p2"][1], sl["thickness"], sl["fill"] * 100, sl.get("crossings", "?"),
        sl.get("mode", "?"))))
    log("Phía xe tới : %s" % scene.get("approach_side"))
    log("Vùng chờ    : %s" % ("có, sâu %s px" % scene.get("waiting_depth_px") if scene.get("waiting_zone") else "không"))
    log("Làn         : %d vạch (%s)" % (len(scene["lanes"]), ", ".join(l["type"] for l in scene["lanes"])))
    log("Vỉa hè      : %s" % (", ".join("%s [%s]" % (s["side"], s["method"]) for s in scene["sidewalks"]) or "không"))
    log("Đèn         : %d ứng viên, đèn chính = %s" % (len(scene["lights"]), scene.get("main_light")))
    for light in scene["lights"][:5]:
        log("   #%d box=%s score=%s xanh-lúc-xe-qua=%s/%s" % (light["id"], light["box"], light["score"],
                                                            light.get("green_ratio", "-"), light.get("crossings_known", "-")))
    log("Thống kê    : %s" % scene["stats"])
    for n in scene["notes"]:
        log("LƯU Ý: " + n)


def main():
    parser = argparse.ArgumentParser(description="Hiệu chỉnh cảnh tự động bằng phát hiện biên")
    parser.add_argument("video")
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-track", action="store_true", help="bỏ bước detector + tracking (nhanh, kém chính xác hơn)")
    parser.add_argument("--track-seconds", type=float, default=None)
    parser.add_argument("--keep-stop-line", action="store_true",
                        help="giữ vạch dừng đã kẻ/sửa tay trên web, chỉ tính lại phần còn lại")
    args = parser.parse_args()
    cfg = config_mod.load_config(args.config)
    config_mod.ensure_dirs(cfg)
    try:
        scene, path = run_calibrate(cfg, args.video, use_tracks=not args.no_track, track_seconds=args.track_seconds,
                                    keep_stop_line=args.keep_stop_line)
    except Exception as exc:
        out_dir = scene_io.debug_dir(cfg, args.video)
        Progress(os.path.join(out_dir, "progress.json"))(100, "Lỗi", done=True, error="%s: %s" % (type(exc).__name__, exc))
        print("[FAIL] %s: %s" % (type(exc).__name__, exc))
        return 1
    summarize(scene)
    print("\nẢnh kiểm tra: %s/ (background.jpg, confidence.jpg, overview.jpg, hough.jpg, edges.jpg, "
          "lights_heat.jpg)" % scene_io.debug_dir(cfg, args.video))
    print("[PASS] Đã lưu %s. Xem và sửa trên web: tab Giám sát -> Hiệu chỉnh cảnh." % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
