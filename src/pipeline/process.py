"""Chạy trọn một video không cần web: ./run.sh process <video> [--detector yolo11n] [--tracker bytetrack]

Xử lý TẤT CẢ frame (không giới hạn tốc độ), lưu bằng chứng vi phạm + CSV như trên web, in tổng kết.
--save-video: ghi thêm video đã vẽ (box, ID, vùng, đèn, vi phạm) vào outputs/processed/.
Dùng để lấy số liệu cho báo cáo (vi phạm trên cả video, FPS xử lý trung bình).

run_process() trả về dict tổng kết để ./run.sh report dùng lại.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

from src.common import config as config_mod
from src.common.video_source import VideoSource
from src.pipeline import frame_pipeline
from src.pipeline.frame_pipeline import FramePipeline


def run_process(cfg, video, detector=None, tracker=None, max_frames=0, save_video=False,
                log=print, detector_obj=None, print_violations=True):
    """Xử lý video, trả về dict tổng kết.

    detector_obj: detector đã tạo sẵn (dùng khi kiểm thử với detector giả) - được đặt vào
    bộ nhớ đệm detector dùng chung dưới tên `detector`.
    FPS ở đây là FPS của pipeline (detect + track + cảnh + vi phạm + vẽ), chưa gồm đọc video
    và mã hóa JPEG cho web.
    """
    detector = detector or config_mod.get(cfg, "detector.active", "yolo11n")
    tracker = tracker or config_mod.get(cfg, "tracker.active", "bytetrack")
    if detector_obj is not None:
        with frame_pipeline._CACHE_LOCK:
            frame_pipeline._DETECTOR_CACHE[detector] = detector_obj

    src = VideoSource(video, cfg).open()
    cfg.setdefault("detector", {})["preload_all"] = False  # chỉ cần 1 detector
    pipe = FramePipeline(cfg, detector, tracker, fps=src.fps)
    pipe.prepare(src.name)
    has_scene = pipe.violation_engine is not None
    if not has_scene:
        log("CẢNH BÁO: chưa có cảnh hiệu chỉnh cho %s -> không phát hiện vi phạm (chạy ./run.sh calibrate %s)"
            % (src.name, src.name))
    writer = None
    out_video = None
    if save_video:
        out_dir = os.path.join(config_mod.get(cfg, "paths.output_dir"), "processed")
        os.makedirs(out_dir, exist_ok=True)
        out_video = os.path.join(out_dir, "%s_%s_%s.mp4" % (os.path.splitext(src.name)[0], detector, tracker))
        writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (src.width, src.height))

    total = src.frame_count if not max_frames else min(max_frames, src.frame_count or max_frames)
    times = []
    stage = {"detect": [], "track": [], "scene": [], "draw": []}
    t_start = time.time()
    while True:
        if max_frames and src.position >= max_frames:
            break
        ok, frame = src.read()
        if not ok:
            break
        t0 = time.time()
        vis, result = pipe.process(frame, {"frame_index": src.position, "frame_count": src.frame_count,
                                           "source": src.name, "source_fps": src.fps,
                                           "process_fps": 1000.0 / max(np.mean(times[-30:]), 1e-6) if times else 0.0})
        times.append((time.time() - t0) * 1000.0)
        for key in stage:
            stage[key].append(pipe.timing_ms.get(key, 0.0))
        if writer is not None:
            writer.write(vis)
        if print_violations:
            for v in result["violations"]:
                log("  [VI PHẠM] #%d %s | %s | track %d | video %s | tin cậy %.2f" % (
                    v["id"], v["ten_vi_pham"], v["ten_loai_xe"], v["track_id"], v["thoi_diem_video"], v["do_tin_cay"]))
        if src.position % 300 == 0:
            log("%d/%s frame | %.1f fps" % (src.position, total or "?", 1000.0 / max(np.mean(times[-300:]), 1e-6)))
    src.release()
    if writer is not None:
        writer.release()

    elapsed = time.time() - t_start
    warm = times[5:] if len(times) > 20 else times  # bỏ vài frame khởi động CUDA
    counts = dict(pipe.violation_engine.counts) if has_scene else {}
    summary = {
        "video": src.name, "detector": detector, "tracker": tracker,
        "backend": (pipe.detector_info or {}).get("backend", ""),
        "frames": len(times), "elapsed_s": round(elapsed, 1),
        "pipeline_ms_mean": round(float(np.mean(warm)), 2) if warm else 0.0,
        "pipeline_ms_p95": round(float(np.percentile(warm, 95)), 2) if warm else 0.0,
        "fps_pipeline": round(1000.0 / max(float(np.mean(warm)), 1e-6), 1) if warm else 0.0,
        "fps_wall": round(len(times) / max(elapsed, 1e-6), 1),
        "stage_ms": {k: round(float(np.mean(v[5:] if len(v) > 20 else v)), 2) if v else 0.0 for k, v in stage.items()},
        "has_scene": has_scene,
        "violations": counts,
        "track": pipe.stats.summary(),
        "evidence_dir": pipe.evidence.folder if (pipe.evidence is not None and pipe.evidence.records) else None,
        "video_out": out_video,
    }
    return summary


def print_summary(s, log=print):
    log("\n=== Tổng kết %s (%s + %s) ===" % (s["video"], s["detector"], s["tracker"]))
    log("Frame: %d | thời gian %.1f s | FPS pipeline TB %.1f (p95 %.1f ms) | FPS thực tế (gồm đọc video) %.1f" % (
        s["frames"], s["elapsed_s"], s["fps_pipeline"], s["pipeline_ms_p95"], s["fps_wall"]))
    st = s["stage_ms"]
    log("Thời gian từng phần (ms/frame): detect %.1f | track %.1f | cảnh %.1f | vẽ %.1f" % (
        st["detect"], st["track"], st["scene"], st["draw"]))
    if s["has_scene"]:
        c = s["violations"]
        log("Vi phạm: vượt đèn đỏ %d | dừng đè vạch %d | lên vỉa hè %d" % (
            c.get("vuot_den_do", 0), c.get("de_vach", 0), c.get("len_via_he", 0)))
    log("Track: %s" % s["track"])
    if s["evidence_dir"]:
        log("Bằng chứng + CSV: %s" % s["evidence_dir"])
    if s["video_out"]:
        log("Video đã vẽ: %s" % s["video_out"])


def main():
    parser = argparse.ArgumentParser(description="Xử lý trọn video, lưu vi phạm")
    parser.add_argument("video")
    parser.add_argument("--detector", default=None)
    parser.add_argument("--tracker", default=None)
    parser.add_argument("--max-frames", type=int, default=0, help="0 = cả video")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = config_mod.load_config(args.config)
    config_mod.ensure_dirs(cfg)
    s = run_process(cfg, args.video, args.detector, args.tracker, args.max_frames, args.save_video)
    print_summary(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
