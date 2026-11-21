"""Chỉ số detector so với ground truth.

Quy ước:
  - Box dạng pixel x1, y1, x2, y2. GT: (lớp, box, bỏ_qua). Dự đoán: (lớp, độ tin cậy, box).
  - Ghép theo TỪNG LỚP, tham lam theo độ tin cậy giảm dần, mỗi GT chỉ ghép 1 lần, IoU >= ngưỡng.
  - GT "bỏ qua" (nhỏ hơn evaluation.min_box_size): không tính vào số GT; dự đoán ghép trúng GT bỏ qua
    không bị tính FP (giống cách COCO xử lý vùng ignore).
  - AP: đường precision bao (envelope), nội suy 101 điểm recall rồi lấy tích phân hình thang
    (giống ultralytics `compute_ap`, để so được với số ultralytics báo). AP50 = IoU 0.5;
    AP50-95 = trung bình 10 ngưỡng IoU 0.50:0.05:0.95.
  - Precision / Recall / F1 "điểm làm việc": chỉ tính dự đoán có độ tin cậy >= conf (detector.conf), IoU 0.5.
  - Ma trận nhầm lẫn: ghép KHÔNG phân biệt lớp (IoU >= 0.5), hàng = lớp GT, cột = lớp dự đoán,
    thêm hàng/cột "nen" (background): cột nen = GT bị bỏ sót (FN), hàng nen = dự đoán thừa (FP).
  - Recall theo kích thước: cạnh sqrt(diện tích) GT < 32 px = nhỏ, 32..96 = vừa, >= 96 = lớn (theo COCO).
"""
import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def compute_ap(recall, precision):
    """AP từ đường recall/precision (cách của ultralytics: envelope + nội suy 101 điểm + hình thang)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(np.interp(x, mrec, mpre), x))


def _match_class(gt_boxes, gt_ignore, pred_boxes, pred_conf, iou_thr):
    """Ghép một lớp trong một ảnh. Trả về (tp bool[M], ignored bool[M], gt_matched bool[N])."""
    order = np.argsort(-pred_conf, kind="stable")
    tp = np.zeros(len(pred_boxes), dtype=bool)
    ign = np.zeros(len(pred_boxes), dtype=bool)
    matched = np.zeros(len(gt_boxes), dtype=bool)
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return tp, ign, matched
    ious = box_iou(pred_boxes, gt_boxes)
    for p in order:
        best, best_iou = -1, iou_thr
        for g in np.argsort(-ious[p]):  # ưu tiên GT không bỏ qua chưa được ghép
            if ious[p, g] < iou_thr:
                break
            if not matched[g] and not gt_ignore[g]:
                best, best_iou = g, ious[p, g]
                break
        if best >= 0:
            matched[best] = True
            tp[p] = True
            continue
        # Không trúng GT thường: nếu trúng GT bỏ qua thì không tính FP
        if np.any((ious[p] >= iou_thr) & gt_ignore):
            ign[p] = True
    return tp, ign, matched


def size_bin(box, bins=(32, 96)):
    side = np.sqrt(max((box[2] - box[0]) * (box[3] - box[1]), 0.0))
    if side < bins[0]:
        return "nho"
    if side < bins[1]:
        return "vua"
    return "lon"


def evaluate(gts, preds, classes, op_conf=0.25, size_bins=(32, 96)):
    """gts: {ảnh: [(lớp_id, [x1,y1,x2,y2], bỏ_qua)]}; preds: {ảnh: [(lớp_id, conf, [x1,y1,x2,y2])]}."""
    nc = len(classes)
    per_class_scores = {c: [] for c in range(nc)}   # (conf, tp[T], ignored)
    n_gt = np.zeros(nc, dtype=int)
    op = {c: {"tp": 0, "fp": 0, "fn": 0} for c in range(nc)}
    confusion = np.zeros((nc + 1, nc + 1), dtype=int)  # chỉ số nc = nền
    size_stats = {}  # (lớp, bin) -> [tìm được, tổng]
    per_image = {}

    for image in sorted(set(gts) | set(preds)):
        g = gts.get(image, [])
        p = preds.get(image, [])
        img_stat = {"tp": 0, "fp": 0, "fn": 0, "gt": 0}
        for c in range(nc):
            gb = np.array([b for k, b, _ in g if k == c], dtype=float).reshape(-1, 4)
            gi = np.array([ig for k, _, ig in g if k == c], dtype=bool)
            pb = np.array([b for k, _, b in p if k == c], dtype=float).reshape(-1, 4)
            pc = np.array([s for k, s, _ in p if k == c], dtype=float)
            n_gt[c] += int((~gi).sum())
            # AP: mọi ngưỡng IoU
            tps = np.zeros((len(pb), len(IOU_THRESHOLDS)), dtype=bool)
            ign = np.zeros(len(pb), dtype=bool)
            for t, thr in enumerate(IOU_THRESHOLDS):
                tp_t, ign_t, _ = _match_class(gb, gi, pb, pc, thr)
                tps[:, t] = tp_t
                if t == 0:
                    ign = ign_t
            for i in range(len(pb)):
                per_class_scores[c].append((pc[i], tps[i], ign[i]))
            # Điểm làm việc: conf >= op_conf, IoU 0.5
            keep = pc >= op_conf
            tp_o, ign_o, matched_o = _match_class(gb, gi, pb[keep], pc[keep], 0.5)
            n_tp, n_fp = int(tp_o.sum()), int((~tp_o & ~ign_o).sum())
            n_fn = int((~matched_o & ~gi).sum())
            op[c]["tp"] += n_tp
            op[c]["fp"] += n_fp
            op[c]["fn"] += n_fn
            img_stat["tp"] += n_tp
            img_stat["fp"] += n_fp
            img_stat["fn"] += n_fn
            img_stat["gt"] += int((~gi).sum())
            for j in range(len(gb)):
                if gi[j]:
                    continue
                key = (c, size_bin(gb[j], size_bins))
                found, total = size_stats.get(key, (0, 0))
                size_stats[key] = (found + int(matched_o[j]), total + 1)
        per_image[image] = img_stat
        # Ma trận nhầm lẫn (không phân biệt lớp khi ghép)
        gk = [(k, b) for k, b, ig in g if not ig]
        pk = [(k, b) for k, s, b in p if s >= op_conf]
        ious = box_iou([b for _, b in gk], [b for _, b in pk]) if gk and pk else np.zeros((len(gk), len(pk)))
        used_g, used_p = set(), set()
        for flat in np.argsort(-ious, axis=None):
            gi_, pi_ = np.unravel_index(flat, ious.shape)
            if ious[gi_, pi_] < 0.5:
                break
            if gi_ in used_g or pi_ in used_p:
                continue
            used_g.add(gi_)
            used_p.add(pi_)
            confusion[gk[gi_][0], pk[pi_][0]] += 1
        for i, (k, _) in enumerate(gk):
            if i not in used_g:
                confusion[k, nc] += 1
        for j, (k, b) in enumerate(pk):
            ignored_hit = any(ig and box_iou([b], [gb_])[0, 0] >= 0.5 for kk, gb_, ig in g)
            if j not in used_p and not ignored_hit:
                confusion[nc, k] += 1

    # AP theo lớp
    results = {"classes": classes, "op_conf": op_conf, "per_class": [], "pr_curves": {}}
    ap50s, aps = [], []
    for c, name in enumerate(classes):
        scores = [s for s in per_class_scores[c] if not s[2]]
        if scores:
            conf = np.array([s[0] for s in scores])
            tp = np.array([s[1] for s in scores]).reshape(-1, len(IOU_THRESHOLDS))
            order = np.argsort(-conf, kind="stable")
            conf, tp = conf[order], tp[order]
            tpc = np.cumsum(tp, axis=0)
            fpc = np.cumsum(~tp, axis=0)
        else:
            conf = np.zeros(0)
            tpc = fpc = np.zeros((0, len(IOU_THRESHOLDS)))
        ap_t = []
        for t in range(len(IOU_THRESHOLDS)):
            if n_gt[c] == 0 or len(conf) == 0:
                ap_t.append(0.0 if n_gt[c] > 0 else float("nan"))
                continue
            recall = tpc[:, t] / float(n_gt[c])
            precision = tpc[:, t] / np.maximum(tpc[:, t] + fpc[:, t], 1e-9)
            ap_t.append(compute_ap(recall, precision))
            if t == 0:
                step = max(1, len(recall) // 200)
                results["pr_curves"][name] = {"recall": recall[::step].round(4).tolist(),
                                              "precision": precision[::step].round(4).tolist(),
                                              "conf": conf[::step].round(4).tolist()}
        tp_o, fp_o, fn_o = op[c]["tp"], op[c]["fp"], op[c]["fn"]
        # Lớp không có GT và không có dự đoán: không có số liệu (None), tránh hiểu nhầm là 0
        prec = tp_o / float(tp_o + fp_o) if tp_o + fp_o else (None if n_gt[c] == 0 else 0.0)
        rec = tp_o / float(tp_o + fn_o) if tp_o + fn_o else None
        f1 = (2 * prec * rec / (prec + rec) if prec and rec else 0.0) if prec is not None and rec is not None else None
        rnd = lambda v: round(v, 4) if v is not None else None  # noqa: E731
        row = {"class": name, "n_gt": int(n_gt[c]), "n_pred": int(len(conf)), "tp": tp_o, "fp": fp_o, "fn": fn_o,
               "precision": rnd(prec), "recall": rnd(rec), "f1": rnd(f1),
               "ap50": round(ap_t[0], 4) if not np.isnan(ap_t[0]) else None,
               "ap50_95": round(float(np.mean(ap_t)), 4) if not np.isnan(ap_t[0]) else None}
        for b in ("nho", "vua", "lon"):
            found, total = size_stats.get((c, b), (0, 0))
            row["recall_" + b] = round(found / float(total), 4) if total else None
            row["n_" + b] = total
        results["per_class"].append(row)
        if n_gt[c] > 0:
            ap50s.append(ap_t[0])
            aps.append(float(np.mean(ap_t)))

    tot_tp = sum(op[c]["tp"] for c in op)
    tot_fp = sum(op[c]["fp"] for c in op)
    tot_fn = sum(op[c]["fn"] for c in op)
    prec = tot_tp / float(tot_tp + tot_fp) if tot_tp + tot_fp else 0.0
    rec = tot_tp / float(tot_tp + tot_fn) if tot_tp + tot_fn else 0.0
    size_all = {}
    for b in ("nho", "vua", "lon"):
        found = sum(size_stats.get((c, b), (0, 0))[0] for c in range(nc))
        total = sum(size_stats.get((c, b), (0, 0))[1] for c in range(nc))
        size_all[b] = {"recall": round(found / float(total), 4) if total else None, "n": total}
    results["overall"] = {
        "map50": round(float(np.mean(ap50s)), 4) if ap50s else 0.0,
        "map50_95": round(float(np.mean(aps)), 4) if aps else 0.0,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        "tp": tot_tp, "fp": tot_fp, "fn": tot_fn, "n_gt": int(n_gt.sum()), "n_images": len(per_image),
        "recall_by_size": size_all,
    }
    results["confusion"] = {"labels": list(classes) + ["nen"], "matrix": confusion.tolist()}
    results["per_image"] = per_image
    return results
