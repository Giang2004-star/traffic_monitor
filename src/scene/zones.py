"""Tạo vùng chờ và vùng đè vạch từ vạch dừng.

- approach_side: +1 hoặc -1, phía xe đi TỚI vạch dừng tính theo pháp tuyến của vạch (p1 -> p2).
- Vùng chờ: dải trước vạch dừng, sâu depth px về phía xe đi tới (theo lựa chọn của bạn).
- Vùng đè vạch: dải bao quanh vạch dừng, dày = độ dày vạch + 2 * overlap_margin_px.
  Xe dừng có điểm tiếp đất trong dải này là "đè vạch"; đi qua hết dải khi đỏ mới là vượt đèn (v0.6).
"""
import numpy as np

from src.scene.geometry import clip_polygon_to_image, unit_normal


def band_polygon(p1, p2, offset_a, offset_b):
    """Đa giác giữa hai đường song song với p1-p2, lệch offset_a và offset_b theo pháp tuyến."""
    n = unit_normal(p1, p2)
    p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
    return [list(p1 + n * offset_a), list(p2 + n * offset_a), list(p2 + n * offset_b), list(p1 + n * offset_b)]


def derive_zones(stop_line, approach_side, width, height, cfg, vehicle_height=None):
    """Trả về (waiting_zone, overlap_zone, depth_px)."""
    p = cfg or {}
    p1, p2 = stop_line["p1"], stop_line["p2"]
    thickness = float(stop_line.get("thickness", 6) or 6)
    margin = float(p.get("overlap_margin_px", 4))
    if vehicle_height:
        depth = float(p.get("waiting_depth_factor", 2.0)) * float(vehicle_height)
    else:
        depth = float(p.get("waiting_depth_ratio", 0.15)) * height
    half = thickness / 2.0
    side = 1.0 if approach_side >= 0 else -1.0
    waiting = band_polygon(p1, p2, side * (half + margin), side * (half + margin + depth))
    overlap = band_polygon(p1, p2, -side * (half + margin), side * (half + margin))
    return (clip_polygon_to_image(waiting, width, height), clip_polygon_to_image(overlap, width, height),
            round(depth, 1))
