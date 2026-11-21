"""Hàm hình học dùng chung cho hiệu chỉnh cảnh (điểm, đường thẳng, đa giác)."""
import math

import numpy as np


def line_angle_deg(x1, y1, x2, y2):
    """Góc của đoạn thẳng so với phương ngang, trong khoảng [0, 90] độ."""
    angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180
    return min(angle, 180 - angle)


def line_length(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)


def y_at_x(p1, p2, x):
    """Tung độ của đường thẳng (p1, p2) tại hoành độ x."""
    (x1, y1), (x2, y2) = p1, p2
    if abs(x2 - x1) < 1e-6:
        return (y1 + y2) / 2.0
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1)


def x_at_y(p1, p2, y):
    """Hoành độ của đường thẳng (p1, p2) tại tung độ y."""
    (x1, y1), (x2, y2) = p1, p2
    if abs(y2 - y1) < 1e-6:
        return (x1 + x2) / 2.0
    return x1 + (x2 - x1) * (y - y1) / (y2 - y1)


def unit_normal(p1, p2):
    """Vector pháp tuyến đơn vị của đoạn p1->p2 (quay trái 90 độ)."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    n = math.hypot(dx, dy) or 1.0
    return np.array([-dy / n, dx / n])


def signed_distance(point, p1, p2):
    """Khoảng cách có dấu từ điểm tới đường thẳng p1-p2 (dấu theo pháp tuyến unit_normal)."""
    n = unit_normal(p1, p2)
    return float(np.dot(np.asarray(point, dtype=float) - np.asarray(p1, dtype=float), n))


def clip_polygon_to_image(points, width, height):
    """Kẹp các đỉnh đa giác vào trong ảnh."""
    return [[float(min(max(x, 0), width - 1)), float(min(max(y, 0), height - 1))] for x, y in points]


def point_in_polygon(point, polygon):
    if polygon is None or len(polygon) < 3:
        return False
    import cv2
    contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0


def sample_line(image, p1, p2, step=1.0):
    """Lấy giá trị pixel dọc đoạn p1-p2 (ảnh xám). Trả về (mảng giá trị, mảng toạ độ x, y)."""
    length = max(line_length(p1[0], p1[1], p2[0], p2[1]), 1.0)
    n = int(length / step) + 1
    xs = np.linspace(p1[0], p2[0], n)
    ys = np.linspace(p1[1], p2[1], n)
    h, w = image.shape[:2]
    xi = np.clip(np.round(xs).astype(int), 0, w - 1)
    yi = np.clip(np.round(ys).astype(int), 0, h - 1)
    return image[yi, xi].astype(np.float32), xs, ys
