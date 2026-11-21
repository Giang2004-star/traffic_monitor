"""Tìm vạch phân làn bằng phát hiện biên, trong vùng xe đi tới (phía trước vạch dừng).

- Lấy đoạn Hough "dốc" (góc so với phương ngang >= min_angle_deg).
- Với mỗi đoạn, dịch ngang +-6 px để tìm vị trí mà dọc đường đó sáng hơn hai bên (vạch sơn).
- Chấp nhận cả vạch đứt (độ phủ sơn >= min_fill), đánh dấu liền / đứt.
- Gộp các đường gần trùng nhau, trả về danh sách đường biên làn sắp theo x tại vạch dừng.
"""
import numpy as np

from src.scene.geometry import sample_line, x_at_y


def _paint_profile(gray, p_top, p_bot, dx, half, contrast):
    a = (p_top[0] + dx, p_top[1])
    b = (p_bot[0] + dx, p_bot[1])
    inside, _, _ = sample_line(gray, a, b)
    left, _, _ = sample_line(gray, (a[0] - half, a[1]), (b[0] - half, b[1]))
    right, _, _ = sample_line(gray, (a[0] + half, a[1]), (b[0] + half, b[1]))
    n = min(len(inside), len(left), len(right))
    return (inside[:n] - np.maximum(left[:n], right[:n])) > contrast


def find_lane_lines(gray, segments, width, height, y_top, y_bottom, cfg):
    """y_top..y_bottom: vùng xét (giữa vạch dừng và mép ảnh phía xe đi tới)."""
    p = cfg or {}
    min_angle = float(p.get("min_angle_deg", 25))
    min_len = float(p.get("min_length_ratio", 0.08)) * height
    contrast = float(p.get("min_contrast", 15))
    min_fill = float(p.get("min_fill", 0.25))
    merge_px = float(p.get("merge_px", 15))
    lo, hi = min(y_top, y_bottom), max(y_top, y_bottom)
    if hi - lo < 10:
        return []
    lines = []
    for s in segments:
        if s["angle"] < min_angle or s["length"] < min_len:
            continue
        ymid = (s["y1"] + s["y2"]) / 2.0
        if not (lo <= ymid <= hi):
            continue
        p1, p2 = (s["x1"], s["y1"]), (s["x2"], s["y2"])
        top = (x_at_y(p1, p2, lo), lo)
        bot = (x_at_y(p1, p2, hi), hi)
        fills = []
        for dx in range(-6, 7):
            paint = _paint_profile(gray, top, bot, dx, 7.0, contrast)
            fills.append(float(paint.mean()) if len(paint) else 0.0)
        fill = max(fills)
        # Tâm vạch = giữa các vị trí đạt gần mức phủ cao nhất (vạch sơn có bề rộng vài px)
        good = [dx for dx, f in zip(range(-6, 7), fills) if f >= 0.9 * fill]
        dx = (min(good) + max(good)) / 2.0 if good else 0.0
        if fill < min_fill:
            continue
        lines.append({"p1": [float(top[0] + dx), float(lo)], "p2": [float(bot[0] + dx), float(hi)],
                      "fill": round(fill, 3), "type": "solid" if fill > 0.75 else "dashed"})
    # Gộp đường gần trùng (giữ đường có độ phủ sơn cao hơn)
    lines.sort(key=lambda l: -l["fill"])
    kept = []
    for l in lines:
        if all(abs(l["p1"][0] - k["p1"][0]) > merge_px or abs(l["p2"][0] - k["p2"][0]) > 2 * merge_px for k in kept):
            kept.append(l)
    # Bỏ đường nằm hoàn toàn ngoài ảnh
    kept = [l for l in kept if -width * 0.2 < l["p1"][0] < width * 1.2 and -width * 0.2 < l["p2"][0] < width * 1.2]
    return sorted(kept, key=lambda l: l["p1"][0])
