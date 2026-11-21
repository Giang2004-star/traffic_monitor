"""Tracker: ByteTrack (tự viết) và DeepSORT (deep-sort-realtime + ReID theo lô), chung giao diện BaseTracker."""
from src.trackers.base import BaseTracker, Track  # noqa: F401

AVAILABLE_TRACKERS = ["bytetrack", "deepsort"]


def create_tracker(name, cfg, fps=30.0):
    """Tạo tracker theo tên. Tracker có trạng thái nên mỗi phiên tạo mới (ID đánh lại từ 1)."""
    if name == "bytetrack":
        from src.trackers.bytetrack import ByteTracker
        return ByteTracker(cfg, fps)
    if name == "deepsort":
        from src.trackers.deepsort_tracker import DeepSortTracker  # import muộn: cần torch
        return DeepSortTracker(cfg, fps)
    raise ValueError("Tracker không hợp lệ: %s (chọn %s)" % (name, AVAILABLE_TRACKERS))
