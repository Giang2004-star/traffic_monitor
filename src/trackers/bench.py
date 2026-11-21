"""Đo nhanh ByteTrack và DeepSORT trên CÙNG detection: ./run.sh bench-track <video>

- Detector (mặc định detector.active) chạy MỘT lần mỗi frame với ngưỡng thấp nhất (0.1), lưu lại.
- Mỗi tracker nhận đúng các detection đó (tự lọc theo ngưỡng của nó: ByteTrack 0.1, DeepSORT 0.25).
- In: ms track (DeepSORT gồm cả ReID), số ID, tỉ lệ track ngắn, độ dài track trung bình,
  FPS ước tính = 1000 / (ms detect + ms track). Lưu CSV vào evaluation.results_dir.
Frame được giữ trong RAM (300 frame 886x390 khoảng 300 MB). So sánh đầy đủ: ./run.sh compare (v0.7).

--profile: bọc tracker.update bằng cProfile, in 15 hàm có thời gian tích lũy lớn nhất và lưu
profile_<tracker>.txt / .prof cạnh CSV. Dùng để tìm chỗ nghẽn (ví dụ phần ghép cặp của DeepSORT).
Khi bật profile, thời gian đo bị đội lên khoảng 10-30% - chỉ dùng để so tỉ lệ giữa các hàm.
"""
import argparse
import cProfile
import csv
import io
import os
import pstats
import sys
import time

import numpy as np

from src.common import config as config_mod
from src.common.video_source import VideoSource
from src.detectors import create_detector
from src.trackers import AVAILABLE_TRACKERS, create_tracker
from src.trackers.stats import TrackStats


def collect(cfg, video, n_frames, detector_name, low_conf):
    detector = create_detector(detector_name, cfg)
    src = VideoSource(video, cfg).open()
    frames, dets, det_ms = [], [], []
    while len(frames) < n_frames:
        ok, frame = src.read()
        if not ok:
            break
        frames.append(frame)
        dets.append(detector.detect(frame, conf=low_conf))
        det_ms.append(detector.last_time_ms)
    fps = src.fps
    src.release()
    return frames, dets, det_ms, fps, detector.backend


def format_profile(profiler, top=15):
    """Hai bảng: top hàm theo cumulative (gồm hàm con) và theo tottime (chỉ thân hàm).
    tottime cho biết chính xác chỗ tốn CPU (ví dụ numpy/scipy trong phần ghép cặp)."""
    buf = io.StringIO()
    stats = pstats.Stats(profiler, stream=buf)
    stats.strip_dirs()
    buf.write("### Sắp theo cumulative (gồm cả hàm con)\n")
    stats.sort_stats("cumulative").print_stats(top)
    buf.write("### Sắp theo tottime (chỉ thời gian trong thân hàm)\n")
    stats.sort_stats("tottime").print_stats(top)
    return buf.getvalue()


def run_tracker(name, cfg, frames, dets, fps, profiler=None):
    tracker = create_tracker(name, cfg, fps)
    trk = cfg.get("tracker") or {}
    stats = TrackStats(trk.get("short_track_frames", 10), trk.get("finish_after_frames", 30))
    times, reid, details = [], [], []
    for i, (frame, det) in enumerate(zip(frames, dets)):
        t0 = time.time()
        if profiler is not None and i >= 5:  # bỏ 5 frame khởi động CUDA khỏi profile
            profiler.enable()
            tracks = tracker.update(det, frame)
            profiler.disable()
        else:
            tracks = tracker.update(det, frame)
        times.append((time.time() - t0) * 1000.0)
        reid.append(getattr(tracker, "reid_ms", 0.0))
        if hasattr(tracker, "timing_detail"):
            details.append(tracker.timing_detail())
        stats.update(tracks, i + 1)
    # Đẩy thêm frame rỗng để mọi track được tính là đã kết thúc
    stats.frame_index += stats.finish_after + 1
    detail = {}
    if details:
        warm = details[5:] if len(details) > 10 else details
        for key in ("reid_prep_ms", "reid_gpu_ms", "match_ms", "reid_batch"):
            detail[key] = round(float(np.mean([d[key] for d in warm])), 2)
        detail["reid_gpu_ms_max"] = round(float(np.max([d["reid_gpu_ms"] for d in warm])), 2)
    return np.array(times), np.array(reid), stats.summary(), detail


def main():
    parser = argparse.ArgumentParser(description="Đo tốc độ và độ ổn định ID của tracker")
    parser.add_argument("video")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--detector", default=None)
    parser.add_argument("--trackers", nargs="*", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--profile", action="store_true", help="cProfile phần tracker.update")
    parser.add_argument("--top", type=int, default=15, help="số hàm in ra khi --profile")
    args = parser.parse_args()
    cfg = config_mod.load_config(args.config)
    detector_name = args.detector or config_mod.get(cfg, "detector.active", "yolo11n")
    names = args.trackers or config_mod.get(cfg, "tracker.options", AVAILABLE_TRACKERS)
    low_conf = min(float(config_mod.get(cfg, "tracker.bytetrack.track_low_thresh", 0.1)),
                   float(config_mod.get(cfg, "tracker.deepsort.det_conf", 0.25)))

    print("OPENBLAS_NUM_THREADS=%s | OMP_NUM_THREADS=%s" % (os.environ.get("OPENBLAS_NUM_THREADS", "(mặc định)"),
                                                          os.environ.get("OMP_NUM_THREADS", "(mặc định)")))
    print("Detect %d frame của %s bằng %s (conf %.2f) ..." % (args.frames, args.video, detector_name, low_conf))
    frames, dets, det_ms, fps, backend = collect(cfg, args.video, args.frames, detector_name, low_conf)
    if not frames:
        print("[FAIL] không đọc được frame nào")
        return 1
    det_mean = float(np.mean(det_ms))
    print("Detect: %d frame, %s [%s], %.2f ms/frame" % (len(frames), detector_name, backend, det_mean))

    out_dir = config_mod.get(cfg, "evaluation.results_dir")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.video))[0]
    rows = []
    for name in names:
        print("\n== %s" % name)
        profiler = cProfile.Profile() if args.profile else None
        try:
            times, reid, summary, detail = run_tracker(name, cfg, frames, dets, fps, profiler)
        except Exception as exc:
            print("[FAIL] %s: %s: %s" % (name, type(exc).__name__, exc))
            continue
        warm = times[5:] if len(times) > 10 else times  # bỏ vài frame đầu (khởi động CUDA)
        row = {"tracker": name, "detector": detector_name, "frames": len(times),
               "track_ms_mean": round(float(warm.mean()), 2), "track_ms_p95": round(float(np.percentile(warm, 95)), 2),
               "reid_ms_mean": round(float(reid[5:].mean() if len(reid) > 10 else reid.mean()), 2),
               "detect_ms_mean": round(det_mean, 2),
               "fps_est": round(1000.0 / (det_mean + float(warm.mean())), 1)}
        row.update(summary)
        row.update(detail)
        rows.append(row)
        print("  track %.2f ms/frame (p95 %.2f)%s | FPS ước tính detect+track %.1f" % (
            row["track_ms_mean"], row["track_ms_p95"],
            (", trong đó ReID %.2f ms" % row["reid_ms_mean"]) if name == "deepsort" else "", row["fps_est"]))
        if detail:
            print("  chi tiết: cắt ảnh %.2f ms | GPU %.2f ms (max %.2f) | ghép cặp DeepSORT %.2f ms | TB %.1f crop/frame" % (
                detail["reid_prep_ms"], detail["reid_gpu_ms"], detail["reid_gpu_ms_max"], detail["match_ms"],
                detail["reid_batch"]))
        print("  ID: %d | track kết thúc: %d | track ngắn (<%d frame): %d (%.0f%%) | độ dài TB %.1f frame" % (
            summary["unique_ids"], summary["finished"], int(config_mod.get(cfg, "tracker.short_track_frames", 10)),
            summary["short_tracks"], summary["short_ratio"] * 100, summary["mean_length"]))
        if profiler is not None:
            text = format_profile(profiler, args.top)
            base = os.path.join(out_dir, "profile_%s_%s_%s" % (name, stem, detector_name))
            profiler.dump_stats(base + ".prof")
            with open(base + ".txt", "w", encoding="utf-8") as f:
                f.write(text)
            print("  --- cProfile top %d (đơn vị giây, tổng cho %d frame) ---" % (args.top, max(len(times) - 5, 0)))
            print("\n".join("  " + line for line in text.splitlines() if line.strip()))
            print("  Đã lưu %s.txt (.prof mở bằng snakeviz nếu có)" % base)
    if not rows:
        return 1
    out_csv = os.path.join(out_dir, "bench_trackers_%s_%s.csv" % (stem, detector_name))
    fieldnames = []
    for row in rows:  # gộp cột của mọi tracker (DeepSORT có thêm cột chi tiết ReID)
        fieldnames += [k for k in row if k not in fieldnames]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print("\nĐã lưu %s" % out_csv)
    print("Lưu ý: FPS ước tính chưa gồm đọc video, vẽ, mã hóa JPEG. Ít ID hơn chưa chắc tốt hơn (có thể gộp nhầm 2 xe).")
    return 0 if len(rows) == len(names) else 1


if __name__ == "__main__":
    sys.exit(main())
