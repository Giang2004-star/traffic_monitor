"""Thống kê track trong một phiên: số ID, độ dài track, tỉ lệ track ngắn, quỹ đạo để vẽ.

Track "kết thúc" = không xuất hiện thêm trong finish_after frame. Tỉ lệ track ngắn chỉ tính trên
track đã kết thúc (track đang chạy còn dài thêm được). Số liệu này dùng cho so sánh ByteTrack/DeepSORT.
"""
from collections import deque


class TrackStats(object):
    def __init__(self, short_track_frames=10, finish_after=30, trail_length=20):
        self.short_track_frames = int(short_track_frames)
        self.finish_after = int(finish_after)
        self.trail_length = int(trail_length)
        self.reset()

    def reset(self):
        self.first_seen = {}
        self.last_seen = {}
        self.length = {}
        self.trails = {}
        self.frame_index = 0
        self.active_ids = []

    def update(self, tracks, frame_index):
        self.frame_index = frame_index
        self.active_ids = []
        for t in tracks:
            tid = t.track_id
            self.active_ids.append(tid)
            self.first_seen.setdefault(tid, frame_index)
            self.last_seen[tid] = frame_index
            self.length[tid] = self.length.get(tid, 0) + 1
            trail = self.trails.setdefault(tid, deque(maxlen=self.trail_length))
            trail.append(t.bottom_center)
        # Xóa quỹ đạo của track đã kết thúc cho nhẹ bộ nhớ (vẫn giữ số liệu độ dài)
        for tid in [k for k, last in self.last_seen.items()
                    if frame_index - last > self.finish_after and k in self.trails]:
            del self.trails[tid]

    def summary(self):
        finished = [tid for tid, last in self.last_seen.items() if self.frame_index - last > self.finish_after]
        short = [tid for tid in finished if self.length[tid] < self.short_track_frames]
        lengths = [self.length[t] for t in finished]
        return {
            "unique_ids": len(self.first_seen),
            "active": len(self.active_ids),
            "finished": len(finished),
            "short_tracks": len(short),
            "short_ratio": round(len(short) / float(len(finished)), 3) if finished else 0.0,
            "mean_length": round(sum(lengths) / float(len(lengths)), 1) if lengths else 0.0,
        }
