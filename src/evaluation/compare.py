"""So sánh YOLOv8n vs YOLO11n và ByteTrack vs DeepSORT trên cùng video: ./run.sh compare <video>

Cách đo (công bằng giữa các cặp):
  - Mỗi detector chạy MỘT lần trên các frame (ngưỡng thấp nhất mà các tracker cần), lưu kết quả detect.
  - Mỗi tracker đọc lại đúng các frame đó và dùng đúng kết quả detect đó (tự lọc theo ngưỡng của nó).
  - Không có web, không vẽ, không mã hóa JPEG: FPS = 1000 / (ms detect + ms track) là FPS của pipeline lõi.
Chỉ số tracker (không có ground truth tracking nên chỉ là chỉ số gián tiếp):
  số ID, số track kết thúc, tỉ lệ track ngắn (< tracker.short_track_frames frame), độ dài TB.
  Ít ID hơn chưa chắc tốt hơn (có thể gộp nhầm 2 xe); nhiều track ngắn = ID hay bị đứt.
Kết quả: evaluation.results_dir/compare_<video>_<thời điểm>/compare.csv, compare.json, *.png
và evaluation.results_dir/latest_compare.json.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

from src.common import config as config_mod
from src.common.video_source import VideoSource
from src.evaluation import plots
from src.trackers import create_tracker
from src.trackers.stats import TrackStats


def detect_pass(cfg, video, detector_name, conf, max_frames, detector=None, log=print):
    from src.detectors import create_detector
    detector = detector or create_detector(detector_name, cfg)
    src = VideoSource(video, cfg).open()
    dets, ms = [], []
    while not max_frames or len(dets) < max_frames:
        ok, frame = src.read()
        if not ok:
            break
        dets.append(detector.detect(frame, conf=conf))
        ms.append(detector.last_time_ms)
        if len(dets) % 600 == 0:
            log("    detect %d frame" % len(dets))
    fps = src.fps
    src.release()
    return dets, np.array(ms), fps, getattr(detector, "backend", "?")


def track_pass(cfg, video, tracker_name, dets, fps):
    tracker = create_tracker(tracker_name, cfg, fps)
    trk = cfg.get("tracker") or {}
    stats = TrackStats(trk.get("short_track_frames", 10), trk.get("finish_after_frames", 30))
    src = VideoSource(video, cfg).open()
    ms, reid = [], []
    for i, d in enumerate(dets):
        ok, frame = src.read()
        if not ok:
            break
        t0 = time.time()
        tracks = tracker.update(d, frame)
        ms.append((time.time() - t0) * 1000.0)
        reid.append(getattr(tracker, "reid_ms", 0.0))
        stats.update(tracks, i + 1)
    src.release()
    stats.frame_index += stats.finish_after + 1  # coi mọi track đã kết thúc
    return np.array(ms), np.array(reid), stats.summary()


def run_compare(cfg, video, detectors=None, trackers=None, max_frames=1800, log=print, detector_factory=None):
    detectors = detectors or config_mod.get(cfg, "detector.options", ["yolo11n", "yolov8n"])
    trackers = trackers or config_mod.get(cfg, "tracker.options", ["bytetrack", "deepsort"])
    low_conf = min(float(config_mod.get(cfg, "tracker.bytetrack.track_low_thresh", 0.1)),
                   float(config_mod.get(cfg, "tracker.deepsort.det_conf", 0.25)))
    rows = []
    for det_name in detectors:
        log("\n== Detector %s: detect (conf %.2f)" % (det_name, low_conf))
        dets, det_ms, fps, backend = detect_pass(cfg, video, det_name, low_conf, max_frames,
                                                 detector_factory(det_name) if detector_factory else None, log)
        if not dets:
            raise IOError("Không đọc được frame nào từ %s" % video)
        warm = det_ms[5:] if len(det_ms) > 20 else det_ms
        n_boxes = sum(len([x for x in d if x.confidence >= float(config_mod.get(cfg, "detector.conf", 0.25))]) for d in dets)
        log("    %d frame, %.2f ms/frame, %.1f box/frame (conf >= %.2f)" % (
            len(dets), warm.mean(), n_boxes / float(len(dets)), float(config_mod.get(cfg, "detector.conf", 0.25))))
        for trk_name in trackers:
            log("  -- %s + %s" % (det_name, trk_name))
            try:
                trk_ms, reid_ms, summary = track_pass(cfg, video, trk_name, dets, fps)
            except Exception as exc:
                log("  [FAIL] %s: %s: %s" % (trk_name, type(exc).__name__, exc))
                continue
            tw = trk_ms[5:] if len(trk_ms) > 20 else trk_ms
            row = {"detector": det_name, "tracker": trk_name, "backend": backend, "frames": len(dets),
                   "detect_ms_mean": round(float(warm.mean()), 2), "detect_ms_p95": round(float(np.percentile(warm, 95)), 2),
                   "track_ms_mean": round(float(tw.mean()), 2), "track_ms_p95": round(float(np.percentile(tw, 95)), 2),
                   "reid_ms_mean": round(float(reid_ms[5:].mean() if len(reid_ms) > 20 else reid_ms.mean()), 2),
                   "fps_pipeline": round(1000.0 / (float(warm.mean()) + float(tw.mean())), 1),
                   "boxes_per_frame": round(n_boxes / float(len(dets)), 2)}
            row.update(summary)
            rows.append(row)
            log("     FPS %.1f (detect %.1f + track %.1f ms) | ID %d | track ngắn %.0f%% | độ dài TB %.1f" % (
                row["fps_pipeline"], row["detect_ms_mean"], row["track_ms_mean"], summary["unique_ids"],
                summary["short_ratio"] * 100, summary["mean_length"]))
    if not rows:
        raise RuntimeError("Không cặp detector + tracker nào chạy được")

    stem = os.path.splitext(os.path.basename(video))[0]
    run_dir = os.path.join(config_mod.get(cfg, "evaluation.results_dir"),
                           "compare_%s_%s" % (stem, time.strftime("%Y%m%d_%H%M%S")))
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "compare.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    labels = ["%s + %s" % (r["detector"], r["tracker"]) for r in rows]
    plots.grouped_bars(os.path.join(run_dir, "compare_fps.png"), "FPS pipeline (detect + track) – %s" % stem,
                       labels, [("FPS", [r["fps_pipeline"] for r in rows])], "FPS",
                       ylim=(0, max(r["fps_pipeline"] for r in rows) * 1.2), fmt="%.1f")
    plots.grouped_bars(os.path.join(run_dir, "compare_ids.png"), "Số ID và số track ngắn – %s" % stem,
                       labels, [("Số ID", [r["unique_ids"] for r in rows]), ("Track ngắn", [r["short_tracks"] for r in rows])],
                       "Số lượng", ylim=(0, max(r["unique_ids"] for r in rows) * 1.25 + 1), fmt="%d")
    result = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "video": os.path.basename(video),
              "max_frames": max_frames, "rows": rows,
              "files": sorted(f for f in os.listdir(run_dir) if f.endswith((".png", ".csv")))}
    with open(os.path.join(run_dir, "compare.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    with open(os.path.join(config_mod.get(cfg, "evaluation.results_dir"), "latest_compare.json"), "w") as f:
        json.dump({"run_dir": os.path.basename(run_dir)}, f)
    return result, run_dir


def main():
    parser = argparse.ArgumentParser(description="So sánh detector x tracker trên một video")
    parser.add_argument("video")
    parser.add_argument("--max-frames", type=int, default=1800, help="số frame đầu (0 = cả video)")
    parser.add_argument("--detectors", nargs="*", default=None)
    parser.add_argument("--trackers", nargs="*", default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = config_mod.load_config(args.config)
    config_mod.ensure_dirs(cfg)
    try:
        result, run_dir = run_compare(cfg, args.video, args.detectors, args.trackers, args.max_frames)
    except (IOError, RuntimeError) as exc:
        print("[FAIL] %s" % exc)
        return 1
    print("\n[PASS] Kết quả: %s/compare.csv" % run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
