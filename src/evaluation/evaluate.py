"""Đánh giá detector với ground truth: ./run.sh eval [--detectors yolo11n yolov8n]

Cần đã chạy ./run.sh gt-import (ground_truth_dir/gt/images + labels).
Với mỗi detector: detect mọi ảnh GT với ngưỡng rất thấp (evaluation.eval_conf, để vẽ được cả đường PR),
đo thời gian detect, rồi tính chỉ số (det_metrics.py). Lưu vào evaluation.results_dir/eval_<thời điểm>/:
    summary.json                 toàn bộ kết quả (web đọc file này)
    detectors_overall.csv        mỗi detector 1 dòng: mAP50, mAP50-95, P, R, F1, recall theo kích thước, ms, FPS
    per_class.csv                mỗi (detector, lớp) 1 dòng
    confusion_<detector>.csv, pr_<detector>.csv
    *.png                        đường PR, ma trận nhầm lẫn, so sánh detector, recall theo kích thước
    errors/<detector>/           ảnh lỗi: GT xanh lá, TP xanh dương, FP đỏ, FN vàng (ảnh nhiều lỗi nhất)
và ghi evaluation.results_dir/latest_eval.json trỏ tới lần chạy mới nhất.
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
from src.evaluation import plots
from src.evaluation.det_metrics import evaluate, box_iou


def load_gt(cfg, min_box_size=0):
    """Đọc ground_truth_dir/gt: {ảnh: [(lớp, box px, bỏ_qua)]}, {ảnh: đường dẫn}."""
    root = os.path.join(config_mod.get(cfg, "paths.ground_truth_dir"), "gt")
    img_dir, lbl_dir = os.path.join(root, "images"), os.path.join(root, "labels")
    if not os.path.isdir(img_dir):
        raise IOError("Chưa có ground truth ở %s -> chạy ./run.sh gt-import <file_export.zip>" % root)
    gts, paths = {}, {}
    for name in sorted(os.listdir(img_dir)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        path = os.path.join(img_dir, name)
        img = cv2.imread(path)
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = []
        lbl = os.path.join(lbl_dir, stem + ".txt")
        if os.path.isfile(lbl):
            for line in open(lbl):
                parts = line.split()
                if len(parts) != 5:
                    continue
                c, cx, cy, bw, bh = int(parts[0]), *[float(v) for v in parts[1:]]
                box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                ignore = min(box[2] - box[0], box[3] - box[1]) < min_box_size
                boxes.append((c, box, ignore))
        gts[name] = boxes
        paths[name] = path
    if not gts:
        raise IOError("Không có ảnh ground truth trong %s" % img_dir)
    return gts, paths


def run_detector(name, cfg, paths, conf, classes, log=print):
    from src.detectors import create_detector
    detector = create_detector(name, cfg)
    preds, times = {}, []
    for i, (image, path) in enumerate(sorted(paths.items())):
        frame = cv2.imread(path)
        dets = detector.detect(frame, conf=conf)
        times.append(detector.last_time_ms)
        preds[image] = [(classes.index(d.class_name), d.confidence, d.xyxy()) for d in dets if d.class_name in classes]
    t = np.array(times[3:] if len(times) > 6 else times)  # bỏ vài ảnh đầu (khởi động)
    timing = {"backend": detector.backend, "detect_ms_mean": round(float(t.mean()), 2),
              "detect_ms_p95": round(float(np.percentile(t, 95)), 2), "fps_detect": round(1000.0 / max(t.mean(), 1e-6), 1)}
    log("  %s [%s]: %d ảnh, %.2f ms/ảnh" % (name, detector.backend, len(paths), timing["detect_ms_mean"]))
    del detector
    return preds, timing


def draw_errors(out_dir, gts, preds, paths, classes, op_conf, per_image, top_n=12):
    """Ảnh nhiều lỗi nhất (FP + FN): GT xanh lá, TP xanh dương, FP đỏ, FN vàng."""
    os.makedirs(out_dir, exist_ok=True)
    worst = sorted(per_image.items(), key=lambda kv: -(kv[1]["fp"] + kv[1]["fn"]))[:top_n]
    saved = []
    for image, stat in worst:
        if stat["fp"] + stat["fn"] == 0:
            continue
        img = cv2.imread(paths[image])
        g = [(k, b) for k, b, ig in gts.get(image, []) if not ig]
        p = [(k, s, b) for k, s, b in preds.get(image, []) if s >= op_conf]
        used_g = set()
        for k, s, b in sorted(p, key=lambda x: -x[1]):
            ious = [box_iou([b], [gb])[0, 0] if gk == k and i not in used_g else 0 for i, (gk, gb) in enumerate(g)]
            best = int(np.argmax(ious)) if ious else -1
            ok = best >= 0 and ious[best] >= 0.5
            if ok:
                used_g.add(best)
            color = (255, 120, 0) if ok else (0, 0, 255)
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, 1)
            cv2.putText(img, "%s %.2f" % (classes[k][:6], s), (int(b[0]), max(int(b[1]) - 2, 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
        for i, (k, b) in enumerate(g):
            color = (0, 200, 0) if i in used_g else (0, 220, 255)
            cv2.rectangle(img, (int(b[0]) - 1, int(b[1]) - 1), (int(b[2]) + 1, int(b[3]) + 1), color, 1)
            if i not in used_g:
                cv2.putText(img, "FN %s" % classes[k][:6], (int(b[0]), int(b[3]) + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
        cv2.putText(img, "TP %d  FP %d  FN %d" % (stat["tp"], stat["fp"], stat["fn"]), (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "TP %d  FP %d  FN %d" % (stat["tp"], stat["fp"], stat["fn"]), (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        name = "%02d_%s" % (len(saved) + 1, image)
        cv2.imwrite(os.path.join(out_dir, name), img)
        saved.append({"file": name, "image": image, "tp": stat["tp"], "fp": stat["fp"], "fn": stat["fn"]})
    return saved


def run_eval(cfg, detectors=None, log=print, predict_fn=None):
    """predict_fn(name, paths) -> (preds, timing): thay detector thật khi kiểm thử."""
    ecfg = cfg.get("evaluation") or {}
    classes = list((cfg.get("ground_truth") or {}).get("classes") or ["xe_may", "o_to_con", "xe_tai", "xe_buyt"])
    op_conf = float(config_mod.get(cfg, "detector.conf", 0.25))
    eval_conf = float(ecfg.get("eval_conf", 0.001))
    min_box = float(ecfg.get("min_box_size", 0) or 0)
    bins = tuple(ecfg.get("size_bins", [32, 96]))
    detectors = detectors or config_mod.get(cfg, "detector.options", ["yolo11n", "yolov8n"])
    gts, paths = load_gt(cfg, min_box)
    n_ignored = sum(ig for v in gts.values() for _, _, ig in v)
    log("Ground truth: %d ảnh, %d box (%d box nhỏ hơn %s px bị bỏ qua)" % (
        len(gts), sum(len(v) for v in gts.values()), n_ignored, min_box))

    run_dir = os.path.join(config_mod.get(cfg, "evaluation.results_dir"), "eval_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    summary = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "classes": classes, "op_conf": op_conf,
               "eval_conf": eval_conf, "min_box_size": min_box, "size_bins": list(bins),
               "n_images": len(gts), "n_gt": sum(len(v) for v in gts.values()), "n_ignored": n_ignored,
               "videos": sorted({os.path.splitext(n)[0].rsplit("_f", 1)[0] for n in gts}), "detectors": {}}
    overall_rows, class_rows = [], []
    for name in detectors:
        log("\n== %s" % name)
        try:
            preds, timing = predict_fn(name, paths) if predict_fn else run_detector(name, cfg, paths, eval_conf, classes, log)
        except Exception as exc:
            log("[FAIL] %s: %s: %s" % (name, type(exc).__name__, exc))
            continue
        res = evaluate(gts, preds, classes, op_conf, bins)
        errors = draw_errors(os.path.join(run_dir, "errors", name), gts, preds, paths, classes, op_conf,
                             res["per_image"], int(ecfg.get("error_images", 12)))
        ov = res["overall"]
        log("  mAP50 %.3f | mAP50-95 %.3f | P %.3f R %.3f F1 %.3f (conf %.2f) | TP %d FP %d FN %d" % (
            ov["map50"], ov["map50_95"], ov["precision"], ov["recall"], ov["f1"], op_conf, ov["tp"], ov["fp"], ov["fn"]))
        log("  recall theo kích thước: " + ", ".join("%s %s (n=%d)" % (b, v["recall"], v["n"])
                                                    for b, v in ov["recall_by_size"].items()))
        fmt = lambda v: "-" if v is None else "%.3f" % v  # noqa: E731
        for row in res["per_class"]:
            log("    %-9s GT %4d | P %s R %s F1 %s | AP50 %s AP50-95 %s" % (
                row["class"], row["n_gt"], fmt(row["precision"]), fmt(row["recall"]), fmt(row["f1"]),
                fmt(row["ap50"]), fmt(row["ap50_95"])))
        res.pop("per_image")
        res["timing"] = timing
        res["error_images"] = errors
        summary["detectors"][name] = res
        overall_rows.append(dict({"detector": name}, **{k: v for k, v in ov.items() if k != "recall_by_size"},
                                 recall_nho=ov["recall_by_size"]["nho"]["recall"],
                                 recall_vua=ov["recall_by_size"]["vua"]["recall"],
                                 recall_lon=ov["recall_by_size"]["lon"]["recall"], **timing))
        for row in res["per_class"]:
            class_rows.append(dict({"detector": name}, **row))
        with open(os.path.join(run_dir, "confusion_%s.csv" % name), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            labels = res["confusion"]["labels"]
            w.writerow(["GT \\ du doan"] + labels)
            for lab, r in zip(labels, res["confusion"]["matrix"]):
                w.writerow([lab] + r)
        with open(os.path.join(run_dir, "pr_%s.csv" % name), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["class", "recall", "precision", "conf"])
            for cls, curve in res["pr_curves"].items():
                for r_, p_, c_ in zip(curve["recall"], curve["precision"], curve["conf"]):
                    w.writerow([cls, r_, p_, c_])
        plots.pr_curves(os.path.join(run_dir, "pr_%s.png" % name), res, name)
        plots.confusion(os.path.join(run_dir, "confusion_%s.png" % name), res, name)

    if not overall_rows:
        raise RuntimeError("Không detector nào chạy được")
    for fname, rows in (("detectors_overall.csv", overall_rows), ("per_class.csv", class_rows)):
        fields = []
        for r in rows:
            fields += [k for k in r if k not in fields]
        with open(os.path.join(run_dir, fname), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(rows)
    names = [r["detector"] for r in overall_rows]
    plots.grouped_bars(os.path.join(run_dir, "compare_detectors.png"), "So sánh detector trên ground truth",
                       ["mAP50", "mAP50-95", "Precision", "Recall", "F1"],
                       [(n, [r["map50"], r["map50_95"], r["precision"], r["recall"], r["f1"]]) for n, r in zip(names, overall_rows)],
                       "Giá trị (0–1)")
    plots.grouped_bars(os.path.join(run_dir, "recall_by_size.png"), "Recall theo kích thước xe (IoU 0.5)",
                       ["Nhỏ (<%d px)" % bins[0], "Vừa", "Lớn (>=%d px)" % bins[1]],
                       [(n, [r["recall_nho"], r["recall_vua"], r["recall_lon"]]) for n, r in zip(names, overall_rows)],
                       "Recall")
    summary["files"] = sorted(f for f in os.listdir(run_dir) if f.endswith((".png", ".csv")))
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    latest = os.path.join(config_mod.get(cfg, "evaluation.results_dir"), "latest_eval.json")
    with open(latest, "w", encoding="utf-8") as f:
        json.dump({"run_dir": os.path.basename(run_dir)}, f)
    return summary, run_dir


def main():
    parser = argparse.ArgumentParser(description="Đánh giá detector với ground truth Roboflow")
    parser.add_argument("--detectors", nargs="*", default=None)
    parser.add_argument("--min-box-size", type=float, default=None, help="bỏ qua GT có cạnh ngắn < giá trị này (px)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = config_mod.load_config(args.config)
    if args.min_box_size is not None:
        cfg.setdefault("evaluation", {})["min_box_size"] = args.min_box_size
    try:
        summary, run_dir = run_eval(cfg, args.detectors)
    except (IOError, RuntimeError) as exc:
        print("[FAIL] %s" % exc)
        return 1
    print("\n[PASS] Kết quả: %s (xem tab Đánh giá và so sánh trên web)" % run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
