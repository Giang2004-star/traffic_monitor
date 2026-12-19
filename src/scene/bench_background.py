"""So sánh cách tính ảnh nền cũ (v1.0) và mới (v1.1) trên một video:  ./run.sh bench-bg <video> [...]

Các cách được so:
  median_v1    trung vị 60 frame cách đều trong 60 s đầu (bước 1 của calibrate v1.0)
  masked_v1    trung vị bỏ pixel trong box xe, frame trong 60 s đầu (bước sau tracking của v1.0) - cần box xe
  clean_motion v1.1 chỉ dùng chuyển động (khi không có detector)
  clean_full   v1.1 chuyển động + box xe (mặc định của calibrate)

Box xe lấy từ detector (--detector yolo11n) hoặc từ nhãn ground truth (--gt data/ground_truth/gt: dùng đúng các
frame đã gán nhãn, coi như detector "hoàn hảo" - chạy được cả trên máy không có GPU / không có YOLO).

Thước đo: số ứng viên vạch dừng tìm được trên ảnh nền (đúng pipeline calibrate), độ tin cậy ảnh nền, thời gian;
nếu có ảnh nền thật (--truth) thì thêm sai số tuyệt đối trung bình (MAE) so với ảnh thật.
Kết quả: outputs/bg_compare/<video>/ (ảnh từng cách, compare.jpg, summary.json, summary.md).
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

from src.common import config as config_mod
from src.common.video_source import resolve_source
from src.scene.background import (background_config, confidence_image, estimate_background, masked_median_background,
                                  median_background, read_with_neighbors, sample_frames)
from src.scene.calibrate import analyse_background


def load_gt_boxes(gt_dir, video_stem, width, height):
    """{chỉ số frame: [(x1, y1, x2, y2)]} từ gt_manifest.csv + labels/*.txt (YOLO chuẩn hóa)."""
    manifest = os.path.join(gt_dir, "gt_manifest.csv")
    out = {}
    with open(manifest, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("video") != video_stem:
                continue
            label = os.path.join(gt_dir, "labels", os.path.splitext(row["image"])[0] + ".txt")
            boxes = []
            if os.path.isfile(label):
                with open(label) as lf:
                    for line in lf:
                        parts = line.split()
                        if len(parts) >= 5:
                            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                            boxes.append(((cx - bw / 2) * width, (cy - bh / 2) * height,
                                          (cx + bw / 2) * width, (cy + bh / 2) * height))
            out[int(row["frame"])] = boxes
    return out


def _label(img, text, sub=""):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 44 if sub else 26), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(out, sub, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def run_bench(cfg, video_name, detector_name=None, gt_dir=None, truth_path=None, out_root=None, drop=0.0, seed=0,
              detect_fn=None, box_source=None, roi=None, log=print):
    """roi = (x1, y1, x2, y2): vùng tính thêm MAE riêng (vd. quanh vạch dừng) khi có ảnh nền thật."""
    scfg = cfg.get("scene") or {}
    bcfg = background_config(scfg)
    is_camera, video_path = resolve_source(video_name, cfg)
    if is_camera or not os.path.isfile(video_path):
        raise IOError("Không tìm thấy video %s" % video_name)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    out_dir = os.path.join(out_root or os.path.join(cfg["paths"].get("output_dir", "outputs"), "bg_compare"),
                           stem + ("_drop%02d" % round(100 * drop) if drop else ""))
    os.makedirs(out_dir, exist_ok=True)
    truth = cv2.imread(truth_path) if truth_path else None

    gt = None
    box_source = box_source or ("hàm detect_fn truyền vào" if detect_fn is not None else "không")
    if gt_dir:
        gt = load_gt_boxes(gt_dir, stem, width, height)
        if not gt:
            raise ValueError("Không có nhãn ground truth của video %s trong %s" % (stem, gt_dir))
        if drop > 0:  # giả lập detector bỏ sót: bỏ ngẫu nhiên một phần box (cố định theo seed)
            rng = np.random.RandomState(seed)
            gt = {i: [b for b in boxes if rng.uniform() >= drop] for i, boxes in sorted(gt.items())}
        detect_fn = lambda frame, idx: gt.get(idx, [])  # noqa: E731
        box_source = "ground truth (%d frame%s)" % (len(gt), ", bỏ ngẫu nhiên %.0f%% box" % (100 * drop) if drop else "")
    elif detector_name and detector_name != "none":
        from src.detectors import create_detector
        det = create_detector(detector_name, cfg)
        conf = float(bcfg.get("detector_conf", 0.2))
        detect_fn = lambda frame, idx: det.detect(frame, conf=conf)  # noqa: E731
        box_source = detector_name
    log("Video %s (%dx%d, %.1f fps), box xe: %s" % (stem, width, height, fps, box_source))

    results = {}

    def record(name, bg, conf, seconds, extra=None):
        _, _, _, segments, cands = analyse_background(bg, scfg)
        row = {"seconds": round(seconds, 2), "stop_line_candidates": len(cands), "hough_segments": len(segments)}
        if cands:
            c = cands[0]
            row["best_stop_line"] = {"p1": [round(v, 1) for v in c["p1"]], "p2": [round(v, 1) for v in c["p2"]],
                                     "length_ratio": round(float(c.get("length", 0)) / width, 3),
                                     "score": round(float(c.get("score", 0)), 3)}
        if conf is not None and not np.all(np.isnan(conf)):
            row["mean_confidence"] = round(float(conf.mean()), 3)
            row["low_confidence_ratio"] = round(float((conf < bcfg.get("low_confidence", 0.5)).mean()), 4)
        if truth is not None and truth.shape == bg.shape:
            err = np.abs(bg.astype(np.int16) - truth.astype(np.int16))
            row["mae_vs_truth"] = round(float(err.mean()), 2)
            if roi:
                x1, y1, x2, y2 = [int(v) for v in roi]
                row["mae_roi"] = round(float(err[y1:y2, x1:x2].mean()), 2)
        row.update(extra or {})
        results[name] = row
        img = bg.copy()
        for c in cands[:1]:
            cv2.line(img, tuple(int(v) for v in c["p1"]), tuple(int(v) for v in c["p2"]), (0, 255, 255), 2)
        cv2.imwrite(os.path.join(out_dir, name + ".jpg"), bg)
        if conf is not None and not np.all(np.isnan(conf)):
            cv2.imwrite(os.path.join(out_dir, name + "_confidence.jpg"), confidence_image(bg, conf))
        log("  %-12s %5.1f s | %d ứng viên vạch dừng | %s" % (
            name, seconds, len(cands), ", ".join("%s=%s" % (k, v) for k, v in row.items()
                                                    if k in ("mean_confidence", "low_confidence_ratio", "mae_vs_truth", "mae_roi"))))
        return img

    panels = {}
    # 1. v1.0 bước 1: trung vị 60 frame cách đều trong 60 s đầu
    t0 = time.time()
    frames, _, _ = sample_frames(video_path, int(scfg.get("background_frames_v1", 60)), max_seconds=60)
    panels["median_v1"] = record("median_v1", median_background(frames, 60), None, time.time() - t0)
    del frames

    # 2. v1.0 sau tracking: trung vị bỏ box xe, frame trong 60 s đầu
    if detect_fn is not None:
        t0 = time.time()
        if gt is not None:
            idx = [i for i in sorted(gt) if i <= 60 * fps]
        else:
            idx = np.linspace(int(fps), int(60 * fps), 60).round().astype(int).tolist()
        samples = read_with_neighbors(video_path, idx, 0)
        fr = [f for _, f, _ in samples]
        from src.scene.background import boxes_mask
        masks = [boxes_mask(f.shape, detect_fn(f, i), float(bcfg.get("box_pad", 0.15))) for i, f, _ in samples]
        fallback = median_background(fr, len(fr))
        panels["masked_v1"] = record("masked_v1", masked_median_background(fr, masks, fallback=fallback), None,
                                     time.time() - t0, {"frames": len(fr)})
        del fr, masks

    # 3-4. v1.1
    indices = sorted(gt) if gt is not None else None
    t0 = time.time()
    bg, conf, st = estimate_background(video_path, bcfg, None, indices=indices, log=lambda *a: None)
    panels["clean_motion"] = record("clean_motion", bg, conf, time.time() - t0, {"frames": st["frames"]})
    if detect_fn is not None:
        t0 = time.time()
        bg, conf, st = estimate_background(video_path, bcfg, detect_fn, indices=indices, log=lambda *a: None)
        panels["clean_full"] = record("clean_full", bg, conf, time.time() - t0, {"frames": st["frames"]})

    titles = {"median_v1": "v1.0 trung vi 60 s dau", "masked_v1": "v1.0 trung vi bo box xe (60 s dau)",
              "clean_motion": "v1.1 frame sach - chi chuyen dong", "clean_full": "v1.1 frame sach - chuyen dong + box xe"}
    tiles = []
    for name, img in panels.items():
        r = results[name]
        sub = "%d ung vien vach dung" % r["stop_line_candidates"]
        if "mean_confidence" in r:
            sub += " | tin cay TB %.2f" % r["mean_confidence"]
        if "mae_roi" in r:
            sub += " | MAE vung vach %.1f" % r["mae_roi"]
        elif "mae_vs_truth" in r:
            sub += " | MAE %.1f" % r["mae_vs_truth"]
        tiles.append(_label(img, titles[name], sub))
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(os.path.join(out_dir, "compare.jpg"), grid)

    summary = {"video": stem, "size": [width, height], "fps": fps, "box_source": box_source, "results": results}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    lines = ["# So sánh ảnh nền - %s" % stem, "", "Box xe: %s" % box_source, "",
             "| Cách | Thời gian (s) | Ứng viên vạch dừng | Tin cậy TB | % pixel tin cậy thấp | MAE cả ảnh | MAE vùng vạch |",
             "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            name, r["seconds"], r["stop_line_candidates"], r.get("mean_confidence", "-"),
            "%.1f" % (100 * r["low_confidence_ratio"]) if "low_confidence_ratio" in r else "-",
            r.get("mae_vs_truth", "-"), r.get("mae_roi", "-")))
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("Đã lưu %s (compare.jpg, summary.md)" % out_dir)
    return summary


def main():
    parser = argparse.ArgumentParser(description="So sánh ảnh nền v1.0 (trung vị) và v1.1 (frame sạch)")
    parser.add_argument("video")
    parser.add_argument("--config", default=None)
    parser.add_argument("--detector", default=None, help="tên detector (vd. yolo11n) hoặc none")
    parser.add_argument("--gt", default=None, help="thư mục ground truth (gt_manifest.csv + labels/) thay detector")
    parser.add_argument("--truth", default=None, help="ảnh nền thật (nếu có) để tính MAE")
    parser.add_argument("--drop", type=float, default=0.0, help="với --gt: bỏ ngẫu nhiên tỉ lệ box này (giả lập sót xe)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = config_mod.load_config(args.config)
    config_mod.ensure_dirs(cfg)
    run_bench(cfg, args.video, args.detector, args.gt, args.truth, args.out, args.drop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
