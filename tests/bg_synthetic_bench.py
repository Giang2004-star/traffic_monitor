"""So sánh ảnh nền v1.0 / v1.1 trên video giả CÓ ẢNH NỀN THẬT (đo được sai số):  ./run.sh bench-bg --synthetic

Kịch bản (90 s, 886x390): 60 s đầu tắc đường - 3 ô tô luôn đè lên vạch dừng, cứ 5 s đổi xe khác màu; sau đó đèn
chạy bình thường (70% đỏ, xe đè vạch chờ đèn). Thêm xe máy chạy liên tục, người đi bộ (detector không thấy),
độ sáng cả khung dao động +/-12% (camera tự chỉnh phơi sáng). Hai lần chạy: box xe đúng 100%, và bỏ ngẫu nhiên
30% box (giả lập detector bỏ sót). Thước đo chính: MAE vùng quanh vạch dừng so với ảnh nền thật.
Kết quả: outputs/bg_compare/synth_ket_xe*/ (compare.jpg, summary.md).
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import synthetic_scene as synth  # noqa: E402
from src.common import config as config_mod  # noqa: E402
from src.scene.bench_background import run_bench  # noqa: E402

ROI = (250, 160, 690, 260)   # vùng quanh vạch dừng (x1, y1, x2, y2)


def run(cfg, work_dir, out_root=None, seconds=90, jam_seconds=60, log=print):
    os.makedirs(work_dir, exist_ok=True)
    cfg["paths"]["videos_dir"] = work_dir
    video = os.path.join(work_dir, "synth_ket_xe.mp4")
    truth = synth.make_queue_video(video, seconds=seconds, jam_seconds=jam_seconds)
    truth_path = os.path.join(work_dir, "synth_ket_xe_truth.png")
    cv2.imwrite(truth_path, truth)
    results = {}
    for drop in (0.0, 0.3):
        rng = np.random.RandomState(7)
        keep = {}

        def detect(frame, idx, drop=drop, rng=rng, keep=keep):
            if idx not in keep:  # cùng frame luôn bỏ cùng box (các cách so sánh công bằng)
                keep[idx] = [b for b in synth.queue_boxes(idx) if rng.uniform() >= drop]
            return keep[idx]

        src = "box đúng của video giả" + (", bỏ ngẫu nhiên %.0f%% box" % (100 * drop) if drop else "")
        log("\n== %s" % src)
        out = run_bench(cfg, "synth_ket_xe.mp4", truth_path=truth_path, out_root=out_root, drop=drop,
                        detect_fn=detect, box_source=src, roi=ROI, log=log)
        results[drop] = out["results"]
    return results


def main():
    cfg = config_mod.load_config(None)
    config_mod.ensure_dirs(cfg)
    work = os.path.join(cfg["paths"].get("output_dir", "outputs"), "bg_compare", "_synthetic_video")
    run(cfg, work)
    return 0


if __name__ == "__main__":
    sys.exit(main())
