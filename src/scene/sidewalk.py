"""Tìm vỉa hè bằng phát hiện biên (theo lựa chọn của bạn, không dùng SegFormer).

Mép vỉa hè (bó vỉa) tạo một đường biên dài, dốc, nằm ở rìa trái / phải của mặt đường.
Cách chọn:
  - Ứng viên: đoạn Hough dốc (góc >= min_angle_deg), dài >= min_length_ratio * chiều cao vùng xét.
  - Nếu có điểm tiếp đất của xe từ bước tracking: lấy rìa mặt đường = phân vị 3% / 97% hoành độ
    của các điểm đó; chọn đường biên gần rìa đó nhất NẰM NGOÀI mặt đường (bên trái rìa trái,
    bên phải rìa phải).
  - Không có dữ liệu xe: trong side_ratio bề rộng ảnh mỗi bên, ngoài vạch làn ngoài cùng, chọn
    đường biên GẦN mặt đường nhất trong các đường đủ mạnh (>= 50% đường mạnh nhất).
  - Đường trùng vạch làn (vạch sơn) bị loại khỏi ứng viên mép vỉa hè.
  - Vỉa hè = đa giác giữa đường biên đó và mép ảnh, trong vùng xe đi tới.
Hạn chế: mép vỉa hè mờ, bị xe đỗ che, hoặc góc ngã tư cong thì dễ sai -> sửa bằng kéo thả trên web.
"""
import numpy as np

from src.scene.geometry import x_at_y


def _merge_lines(cands, y_ref, merge_px=12):
    cands = sorted(cands, key=lambda c: -c["length"])
    kept = []
    for c in cands:
        x = x_at_y(c["p1"], c["p2"], y_ref)
        for k in kept:
            if abs(x - k["x_ref"]) < merge_px:
                k["support"] += c["length"]
                break
        else:
            kept.append(dict(c, x_ref=x, support=c["length"]))
    return kept


def find_sidewalks(segments, width, height, y_top, y_bottom, cfg, ground_points=None, lane_lines=None):
    """Trả về (danh sách vỉa hè, ghi chú). Mỗi vỉa hè: {side, polygon, curb:[p1,p2], method, support}."""
    p = cfg or {}
    min_angle = float(p.get("min_angle_deg", 15))
    lo, hi = min(y_top, y_bottom), max(y_top, y_bottom)
    region_h = max(hi - lo, 1.0)
    min_len = float(p.get("min_length_ratio", 0.2)) * region_h
    side_ratio = float(p.get("side_ratio", 0.45))
    y_ref = (lo + hi) / 2.0
    notes = []

    cands = []
    for s in segments:
        if s["angle"] < min_angle or s["length"] < min_len:
            continue
        ymid = (s["y1"] + s["y2"]) / 2.0
        if lo - 5 <= ymid <= hi + 5:
            cands.append({"p1": (s["x1"], s["y1"]), "p2": (s["x2"], s["y2"]), "length": s["length"]})
    lines = _merge_lines(cands, y_ref)

    road_left = road_right = None
    method = "edge"
    if ground_points is not None and len(ground_points) >= 30:
        pts = np.asarray(ground_points, dtype=float)
        pts = pts[(pts[:, 1] >= lo) & (pts[:, 1] <= hi)]
        if len(pts) >= 30:
            road_left, road_right = np.percentile(pts[:, 0], 3), np.percentile(pts[:, 0], 97)
            method = "edge+traffic"
    lane_xs = [x_at_y(l["p1"], l["p2"], y_ref) for l in (lane_lines or [])]

    # Bỏ các đường trùng vạch làn đã tìm (vạch sơn có 2 mép nên tổng biên dài, dễ bị chọn nhầm)
    lines = [l for l in lines if all(abs(l["x_ref"] - lx) > 12 for lx in lane_xs)]

    def closest_strong(pool, key_closest):
        """Trong các đường đủ mạnh (>= 50% đường mạnh nhất), chọn đường gần mặt đường nhất."""
        if not pool:
            return None
        strongest = max(l["support"] for l in pool)
        strong = [l for l in pool if l["support"] >= 0.5 * strongest]
        return max(strong, key=key_closest)

    sidewalks = []
    for side in ("left", "right"):
        if side == "left":
            limit = road_left if road_left is not None else (min(lane_xs) if lane_xs else width * side_ratio)
            pool = [l for l in lines if l["x_ref"] <= limit + 5 and l["x_ref"] <= width * side_ratio + 5]
            pick = closest_strong(pool, lambda l: l["x_ref"])
        else:
            limit = road_right if road_right is not None else (max(lane_xs) if lane_xs else width * (1 - side_ratio))
            pool = [l for l in lines if l["x_ref"] >= limit - 5 and l["x_ref"] >= width * (1 - side_ratio) - 5]
            pick = closest_strong(pool, lambda l: -l["x_ref"])
        if pick is None:
            notes.append("Không tìm thấy mép vỉa hè bên %s" % ("trái" if side == "left" else "phải"))
            continue
        x_top, x_bot = x_at_y(pick["p1"], pick["p2"], lo), x_at_y(pick["p1"], pick["p2"], hi)
        edge_x = 0.0 if side == "left" else width - 1.0
        polygon = [[x_top, lo], [x_bot, hi], [edge_x, hi], [edge_x, lo]]
        polygon = [[float(min(max(x, 0), width - 1)), float(y)] for x, y in polygon]
        sidewalks.append({"side": side, "polygon": polygon, "curb": [[x_top, lo], [x_bot, hi]],
                          "method": method, "support": round(float(pick["support"]), 1)})
    return sidewalks, notes
