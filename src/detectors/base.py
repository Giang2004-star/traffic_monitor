"""Giao diện chung cho mọi detector.

YOLOv8n và YOLO11n (v0.3) đều kế thừa BaseDetector, nên pipeline và web chỉ cần gọi
detector.detect(frame) mà không quan tâm bên dưới là model nào hay là .engine / .pt.
"""
from dataclasses import dataclass
from typing import List


@dataclass
class Detection:
    """Một đối tượng phát hiện được trong frame."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_name: str          # một trong 4 lớp: xe_may, o_to_con, xe_tai, xe_buyt
    source_class_id: int = -1  # id lớp gốc của model (COCO) để debug

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1

    @property
    def bottom_center(self):
        """Điểm giữa cạnh dưới box: điểm tiếp đất của xe, dùng để xét qua vạch / lên vỉa hè."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def xyxy(self):
        return [self.x1, self.y1, self.x2, self.y2]


class BaseDetector(object):
    """Lớp cha của detector. Lớp con phải cài đặt load() và detect()."""

    name = "base"

    def __init__(self, cfg):
        self.cfg = cfg
        self.backend = None      # "engine" hoặc "pt" sau khi load
        self.last_time_ms = 0.0  # thời gian detect frame gần nhất

    def load(self):
        raise NotImplementedError

    def detect(self, frame, conf=None) -> List[Detection]:
        raise NotImplementedError

    def info(self):
        return {"name": self.name, "backend": self.backend}
