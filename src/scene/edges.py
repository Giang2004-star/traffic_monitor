"""Phát hiện biên trên ảnh nền: Canny (ngưỡng tự tính) + Hough tìm đoạn thẳng.

Canny tự chọn ngưỡng theo trung vị độ sáng: thấp = (1 - sigma) * median, cao = (1 + sigma) * median.
Vạch sơn trắng tạo ra HAI biên song song (mép trên và mép dưới của vạch); các module stop_line và
lanes dùng tính chất này để phân biệt vạch sơn với biên khác (bóng cây, mép vỉa hè, nắp cống...).
"""
import cv2
import numpy as np

from src.scene.geometry import line_angle_deg, line_length


def preprocess(background, blur=5):
    """Ảnh xám đã tăng tương phản cục bộ (CLAHE) và làm mờ nhẹ để giảm nhiễu mặt đường."""
    gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if blur and blur > 1:
        gray = cv2.GaussianBlur(gray, (int(blur) | 1, int(blur) | 1), 0)
    return gray


def auto_canny(gray, sigma=0.33):
    """Canny với ngưỡng tự tính theo trung vị (không phải chỉnh tay cho từng video)."""
    median = float(np.median(gray))
    low = int(max(0, (1.0 - sigma) * median))
    high = int(min(255, (1.0 + sigma) * median))
    if high - low < 20:  # ảnh quá phẳng: nới khoảng ngưỡng
        low, high = max(0, low - 10), min(255, high + 10)
    return cv2.Canny(gray, low, high, L2gradient=True), (low, high)


def hough_segments(edges, threshold=40, min_length=30, max_gap=10):
    """Các đoạn thẳng từ HoughLinesP. Mỗi đoạn: dict x1,y1,x2,y2,angle,length."""
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, int(threshold),
                            minLineLength=int(min_length), maxLineGap=int(max_gap))
    segments = []
    if lines is None:
        return segments
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):  # OpenCV 4.x: (N,1,4); OpenCV 5: (N,4)
        if x2 < x1:  # chuẩn hóa: x1 <= x2
            x1, y1, x2, y2 = x2, y2, x1, y1
        segments.append({"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                         "angle": line_angle_deg(x1, y1, x2, y2), "length": line_length(x1, y1, x2, y2)})
    return segments


def draw_segments(image, segments, color=(0, 0, 255), thickness=1):
    out = image.copy()
    for s in segments:
        cv2.line(out, (int(s["x1"]), int(s["y1"])), (int(s["x2"]), int(s["y2"])), color, thickness, cv2.LINE_AA)
    return out
