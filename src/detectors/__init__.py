"""Detector: YOLOv8n và YOLO11n, dùng chung giao diện BaseDetector.

Đổi detector chỉ cần đổi tên ("yolo11n" / "yolov8n"); đường dẫn model lấy từ config models.<ten>.
"""
from src.detectors.base import BaseDetector, Detection  # noqa: F401

AVAILABLE_DETECTORS = ["yolo11n", "yolov8n"]


def create_detector(name, cfg):
    """Tạo VÀ nạp detector theo tên. Có thể mất vài giây (nạp engine + warmup)."""
    if name not in AVAILABLE_DETECTORS:
        raise ValueError("Detector không hợp lệ: %s (chọn %s)" % (name, AVAILABLE_DETECTORS))
    from src.detectors.yolo_detector import YoloDetector  # import muộn: ultralytics nạp chậm
    return YoloDetector(name, cfg).load()
