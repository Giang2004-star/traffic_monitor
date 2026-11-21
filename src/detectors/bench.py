"""Đo nhanh tốc độ các detector trên CÙNG các frame của một video: ./run.sh bench <video>

Mỗi detector được nạp, chạy warmup, rồi detect lần lượt N frame giống nhau (đọc trước vào RAM
để thời gian đọc video không lẫn vào). In bảng ms/frame, FPS detect, số box theo lớp và lưu CSV
vào evaluation.results_dir. Đây là đo detect thuần (chưa track, chưa vẽ).
So sánh đầy đủ detector + tracker có ở ./run.sh compare (v0.7).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

from src.common import config as config_mod
from src.common.video_source import VideoSource
from src.detectors import AVAILABLE_DETECTORS, create_detector


def load_frames(cfg, video, n_frames, start_sec):
    src = VideoSource(video, cfg).open()
    skip = int(start_sec * (src.fps or 30))
    frames = []
    while len(frames) < n_frames:
        ok, frame = src.read()
        if not ok:
            break
        if src.position > skip:
            frames.append(frame)
    src.release()
    return frames, src


def bench_detector(name, cfg, frames, log=print):
    t0 = time.time()
    detector = create_detector(name, cfg)
    load_s = time.time() - t0
    times, counts = [], {}
    for frame in frames:
        dets = detector.detect(frame)
        times.append(detector.last_time_ms)
        for d in dets:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
    arr = np.array(times) if times else np.zeros(1)
    row = {"detector": name, "backend": detector.backend, "model_path": detector.model_path,
           "frames": len(times), "load_s": round(load_s, 1),
           "ms_mean": round(float(arr.mean()), 2), "ms_median": round(float(np.median(arr)), 2),
           "ms_p95": round(float(np.percentile(arr, 95)), 2),
           "fps_detect": round(1000.0 / max(float(arr.mean()), 1e-6), 1)}
    for cls in config_mod.get(cfg, "detector.classes", []):
        row["n_" + cls] = counts.get(cls, 0)
    del detector
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return row


def main():
    parser = argparse.ArgumentParser(description="Đo tốc độ detector")
    parser.add_argument("video", help="tên video trong videos_dir")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--start-sec", type=float, default=2.0)
    parser.add_argument("--detectors", nargs="*", default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = config_mod.load_config(args.config)
    names = args.detectors or config_mod.get(cfg, "detector.options", AVAILABLE_DETECTORS)

    print("Đọc %d frame từ %s ..." % (args.frames, args.video))
    frames, src = load_frames(cfg, args.video, args.frames, args.start_sec)
    if not frames:
        print("[FAIL] không đọc được frame nào")
        return 1
    print("Đã đọc %d frame %dx%d" % (len(frames), frames[0].shape[1], frames[0].shape[0]))

    rows = []
    for name in names:
        print("\n== %s" % name)
        try:
            row = bench_detector(name, cfg, frames)
        except Exception as exc:
            print("[FAIL] %s: %s" % (name, exc))
            continue
        rows.append(row)
        print("  backend=%s | nạp %.1f s | %.2f ms/frame (median %.2f, p95 %.2f) | %.1f FPS detect" % (
            row["backend"], row["load_s"], row["ms_mean"], row["ms_median"], row["ms_p95"], row["fps_detect"]))
        print("  tổng box: " + ", ".join("%s=%d" % (k[2:], v) for k, v in row.items() if k.startswith("n_")))
    if not rows:
        return 1

    out_dir = config_mod.get(cfg, "evaluation.results_dir")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_csv = os.path.join(out_dir, "bench_detectors_%s.csv" % stem)
    fieldnames = []
    for row in rows:
        fieldnames += [k for k in row if k not in fieldnames]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print("\nĐã lưu %s" % out_csv)
    print("Lưu ý: số box khác nhau giữa hai model chưa nói model nào đúng hơn; cần ground truth (v0.7).")
    return 0 if len(rows) == len(names) else 1


if __name__ == "__main__":
    sys.exit(main())
