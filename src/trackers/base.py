"""Giao diện chung cho tracker (ByteTrack, DeepSORT ở v0.4)."""
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Track:
    """Một đối tượng đang được theo dõi qua nhiều frame."""
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    class_name: str
    confidence: float
    age: int = 0                       # số frame đã tồn tại
    history: List[Tuple[float, float]] = field(default_factory=list)  # quỹ đạo điểm tiếp đất

    @property
    def bottom_center(self):
        return ((self.x1 + self.x2) / 2.0, self.y2)


class BaseTracker(object):
    """Lớp cha của tracker. update() nhận detection của 1 frame, trả về danh sách Track."""

    name = "base"

    def __init__(self, cfg):
        self.cfg = cfg
        self.last_time_ms = 0.0

    def update(self, detections, frame) -> List[Track]:
        raise NotImplementedError

    def reset(self):
        raise NotImplementedError
