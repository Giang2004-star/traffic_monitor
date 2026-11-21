"""Tìm vạch dừng bằng phát hiện biên.

Các bước:
  1. Lấy đoạn Hough gần nằm ngang (góc <= max_angle_deg) từ ảnh biên Canny của ảnh nền.
  2. Gom các đoạn cùng một đường biên (cùng góc, cùng vị trí) thành "đường biên".
  3. Ghép CẶP đường biên song song cách nhau thickness px (mép trên + mép dưới của vạch sơn).
  4. Dọc đường giữa của cặp, so độ sáng bên trong với hai bên: vạch sơn phải sáng hơn rõ.
     Ngưỡng tương phản tự HẠ dần (contrast_levels) nếu không tìm thấy.
  5. Kéo dài theo đường giữa tới hết hai đầu phần sơn sáng (cho phép khe nhỏ).
  6. Chấm điểm: dài + liền (ít đứt quãng). Vạch qua đường (các vạch trắng song song) bị đứt
     quãng đều nên điểm thấp -> không nhầm mép vạch qua đường với vạch dừng.
  7. VẠCH MẢNH (1-3 px, v1.0): hai mép quá gần nên Canny chỉ cho một đường biên -> với mỗi đường biên
     ngang, thử thêm giả thuyết "vạch mảnh dày t px nằm sát biên" (dịch đường giữa -3..+3 px,
     t = single_edge_thickness) và kiểm tra sơn sáng hơn hai bên như bước 4.
"""
import numpy as np

from src.scene.geometry import sample_line


def _group_edges(segments, max_angle_deg, min_len, width):
    """Gom đoạn Hough nằm ngang thành các đường biên y = a*x + b."""
    cands = [s for s in segments if s["angle"] <= max_angle_deg and s["length"] >= min_len]
    cands.sort(key=lambda s: -s["length"])
    groups = []
    xc = width / 2.0
    for s in cands:
        a = (s["y2"] - s["y1"]) / max(s["x2"] - s["x1"], 1e-6)
        b = s["y1"] - a * s["x1"]
        yc = a * xc + b
        for g in groups:
            if abs(g["a"] - a) < 0.06 and abs(g["yc"] - yc) < 2.5:
                g["pts"] += [(s["x1"], s["y1"]), (s["x2"], s["y2"])]
                g["xmin"], g["xmax"] = min(g["xmin"], s["x1"]), max(g["xmax"], s["x2"])
                break
        else:
            groups.append({"a": a, "b": b, "yc": yc, "pts": [(s["x1"], s["y1"]), (s["x2"], s["y2"])],
                           "xmin": s["x1"], "xmax": s["x2"]})
    for g in groups:  # khớp lại đường thẳng theo mọi điểm của nhóm
        pts = np.array(g["pts"])
        if len(pts) >= 2 and np.ptp(pts[:, 0]) > 1:
            g["a"], g["b"] = np.polyfit(pts[:, 0], pts[:, 1], 1)
        g["yc"] = g["a"] * xc + g["b"]
    return groups


def _runs(mask, max_gap):
    """Các đoạn liên tục True (gộp khe <= max_gap). Trả về list (start, end) theo chỉ số."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > max_gap + 1:
            runs.append((start, prev))
            start = i
        prev = i
    runs.append((start, prev))
    return runs


def _evaluate_line(gray, a, b, thickness, contrast, max_gap, width, lo, hi):
    """Đánh giá đường giữa y = a*x + b với độ dày thickness: trả về ứng viên hoặc None.
    lo..hi: khoảng x có biên (chỉ nhận đoạn sơn chồng lên khoảng này)."""
    offset = thickness / 2.0 + max(3.0, thickness * 0.8)
    p1, p2 = (0.0, b), (width - 1.0, a * (width - 1.0) + b)
    inside, xs, ys = sample_line(gray, p1, p2)
    up, _, _ = sample_line(gray, (p1[0], p1[1] - offset), (p2[0], p2[1] - offset))
    down, _, _ = sample_line(gray, (p1[0], p1[1] + offset), (p2[0], p2[1] + offset))
    n = min(len(inside), len(up), len(down))
    diff = inside[:n] - np.maximum(up[:n], down[:n])
    paint = diff > contrast
    best = None
    for start, end in _runs(paint, max_gap):
        if end < lo or start > hi:
            continue
        if best is None or end - start > best[1] - best[0]:
            best = (start, end)
    if best is None:
        return None
    start, end = best
    seg = paint[start:end + 1]
    fill = float(seg.mean())
    transitions = int(np.sum(seg[1:] & ~seg[:-1]))  # số lần đứt rồi sáng lại
    return {"p1": [float(xs[start]), float(ys[start])], "p2": [float(xs[end]), float(ys[end])],
            "thickness": float(thickness), "length": float(end - start), "fill": fill,
            "transitions": transitions, "contrast_used": float(contrast),
            "mean_contrast": float(diff[start:end + 1].mean())}


def _evaluate_pair(gray, g_top, g_bot, contrast, max_gap, width):
    """Cặp mép trên + mép dưới của một vạch sơn."""
    a = (g_top["a"] + g_bot["a"]) / 2.0
    b = (g_top["b"] + g_bot["b"]) / 2.0
    thickness = abs(g_bot["yc"] - g_top["yc"])
    lo, hi = int(max(g_top["xmin"], g_bot["xmin"])), int(min(g_top["xmax"], g_bot["xmax"]))
    if hi - lo < 5:
        lo, hi = int(min(g_top["xmin"], g_bot["xmin"])), int(max(g_top["xmax"], g_bot["xmax"]))
    cand = _evaluate_line(gray, a, b, thickness, contrast, max_gap, width, lo, hi)
    if cand is not None:
        cand["mode"] = "pair"
    return cand


def _evaluate_single(gray, g, thicknesses, contrast, max_gap, width):
    """Vạch mảnh: một đường biên -> thử đường giữa lệch -3..+3 px, độ dày trong thicknesses."""
    best = None
    for t in thicknesses:
        for d in np.arange(-3.0, 3.01, 0.5):
            cand = _evaluate_line(gray, g["a"], g["b"] + d, t, contrast, max_gap, width, int(g["xmin"]), int(g["xmax"]))
            if cand is None:
                continue
            key = cand["length"] * cand["fill"] * (1 + 0.01 * cand["mean_contrast"])
            if best is None or key > best[0]:
                best = (key, cand)
    if best is None:
        return None
    best[1]["mode"] = "single_edge"
    return best[1]


def find_stop_lines(gray, segments, width, height, cfg):
    """Trả về danh sách ứng viên vạch dừng, đã sắp theo điểm giảm dần."""
    p = cfg or {}
    max_angle = float(p.get("max_angle_deg", 25))
    min_ratio = float(p.get("min_length_ratio", 0.2))
    min_th, max_th = float(p.get("min_thickness", 3)), float(p.get("max_thickness", 25))
    max_gap = int(p.get("max_gap_px", 6))
    prefer_solid = bool(p.get("prefer_solid", True))
    groups = _group_edges(segments, max_angle, max(10, 0.04 * width), width)
    groups.sort(key=lambda g: g["yc"])
    single_t = [float(t) for t in p.get("single_edge_thickness", [1.5, 2.0, 3.0, 4.0])]

    for contrast in p.get("contrast_levels", [30, 20, 12]):  # tự hạ ngưỡng sáng
        candidates = []
        for i, g_top in enumerate(groups):
            for g_bot in groups[i + 1:]:
                dy = g_bot["yc"] - g_top["yc"]
                if dy < min_th:
                    continue
                if dy > max_th:
                    break
                if abs(g_top["a"] - g_bot["a"]) > 0.06:
                    continue
                cand = _evaluate_pair(gray, g_top, g_bot, contrast, max_gap, width)
                if cand is None or cand["length"] < min_ratio * width:
                    continue
                solid = 1.0 / (1.0 + cand["transitions"] / 3.0) if prefer_solid else 1.0
                cand["score"] = round((cand["length"] / width) * cand["fill"] * solid, 4)
                candidates.append(cand)
        # Vạch mảnh: thử từng đường biên đơn (không cần cặp mép)
        if p.get("single_edge", True):
            for g in groups:
                if g["xmax"] - g["xmin"] < min_ratio * width * 0.5:
                    continue
                cand = _evaluate_single(gray, g, single_t, contrast, max_gap, width)
                if cand is None or cand["length"] < min_ratio * width:
                    continue
                solid = 1.0 / (1.0 + cand["transitions"] / 3.0) if prefer_solid else 1.0
                # Hệ số 0.9: khi thấy được cả hai mép (cặp) thì ưu tiên cặp, biên đơn chỉ thắng khi vạch quá mảnh
                cand["score"] = round((cand["length"] / width) * cand["fill"] * solid * 0.9, 4)
                candidates.append(cand)
        if candidates:
            candidates = _dedupe(sorted(candidates, key=lambda c: -c["score"]))
            for c in candidates:  # độ dày đo thật (dùng cho vùng đè vạch) + căn tâm vào giữa phần sơn
                thick, dy = measure_thickness(gray, c)
                c["thickness"] = round(thick, 1)
                if abs(dy) <= 3:
                    c["p1"][1] += dy
                    c["p2"][1] += dy
            return candidates
    return []


def _dedupe(candidates):
    """Bỏ ứng viên trùng (cùng một vạch được ghép từ nhiều cặp biên)."""
    kept = []
    for c in candidates:
        cy = (c["p1"][1] + c["p2"][1]) / 2.0
        if all(abs(cy - (k["p1"][1] + k["p2"][1]) / 2.0) > max(4.0, k["thickness"]) for k in kept):
            kept.append(c)
    return kept


def measure_thickness(gray, cand, n_samples=25, half_window=10):
    """Đo độ dày vạch bằng mặt cắt dọc tại nhiều điểm: số pixel sáng hơn nửa đường giữa nền và đỉnh.
    Trả về (độ dày, độ lệch tâm theo y) - độ lệch dùng để căn đường giữa vào giữa phần sơn."""
    h, w = gray.shape[:2]
    widths, shifts = [], []
    for t in np.linspace(0.1, 0.9, n_samples):
        x = int(round(cand["p1"][0] + t * (cand["p2"][0] - cand["p1"][0])))
        y = int(round(cand["p1"][1] + t * (cand["p2"][1] - cand["p1"][1])))
        if not (half_window <= y < h - half_window and 0 <= x < w):
            continue
        prof = gray[y - half_window:y + half_window + 1, x].astype(np.float32)
        base = float(np.median(np.r_[prof[:3], prof[-3:]]))
        c = half_window
        peak_i = c - 3 + int(np.argmax(prof[c - 3:c + 4]))
        peak = float(prof[peak_i])
        if peak - base < 10:
            continue
        thr = (peak + base) / 2.0
        lo = hi = peak_i
        while lo - 1 >= 0 and prof[lo - 1] > thr:
            lo -= 1
        while hi + 1 < len(prof) and prof[hi + 1] > thr:
            hi += 1
        widths.append(hi - lo + 1)
        shifts.append((lo + hi) / 2.0 - c)
    if not widths:
        return float(cand.get("thickness", 3.0)), 0.0
    return float(np.median(widths)), float(np.median(shifts))
