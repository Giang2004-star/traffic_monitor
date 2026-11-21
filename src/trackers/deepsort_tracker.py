"""DeepSORT (gói deep-sort-realtime) với ReID tính theo lô trên GPU.

- Tạo DeepSort với embedder=None, tự tính đặc trưng bằng BatchReIDEmbedder rồi truyền vào
  update_tracks(embeds=...). Mỗi frame chỉ một lần forward ReID.
- nn_budget=100 (giới hạn số đặc trưng lưu mỗi track) theo kinh nghiệm phiên trước.
- Chỉ trả về track đã xác nhận (đủ n_init frame) VÀ được ghép với detection ở frame hiện tại,
  để không vẽ "bóng ma" khi xe đã đi khỏi.
"""

import time

from src.trackers.base import BaseTracker, Track
from src.trackers.reid import get_shared_embedder


class DeepSortTracker(BaseTracker):
    name = "deepsort"

    def __init__(self, cfg, fps=30.0):
        super(DeepSortTracker, self).__init__(cfg)
        p = ((cfg.get("tracker") or {}).get("deepsort") or {})
        self.params = {
            "max_age": int(p.get("max_age", 30)),
            "n_init": int(p.get("n_init", 3)),
            "nn_budget": int(p.get("nn_budget", 100)),
            "max_cosine_distance": float(p.get("max_cosine_distance", 0.3)),
            "max_iou_distance": float(p.get("max_iou_distance", 0.7)),
        }
        self.det_conf = float(p.get("det_conf", (cfg.get("detector") or {}).get("conf", 0.25)))
        self.embedder = get_shared_embedder(half=bool(p.get("half", True)))
        self.reid_ms = 0.0
        self.match_ms = 0.0   # thời gian phần còn lại của DeepSORT (Kalman + ghép cặp)
        self.reset()

    @property
    def detector_conf(self):
        return self.det_conf

    def reset(self):
        from deep_sort_realtime.deepsort_tracker import DeepSort
        self.tracker = DeepSort(embedder=None, **self.params)

    def update(self, detections, frame=None):
        dets = [d for d in detections if d.confidence >= self.det_conf]
        boxes = [d.xyxy() for d in dets]
        embeds = self.embedder.embed(frame, boxes)
        self.reid_ms = self.embedder.last_time_ms
        raw = [([d.x1, d.y1, d.width, d.height], d.confidence, d.class_name) for d in dets]
        t0 = time.time()
        tracks = self.tracker.update_tracks(raw, embeds=list(embeds) if len(dets) else [], frame=frame)
        self.match_ms = (time.time() - t0) * 1000.0
        out = []
        for t in tracks:
            if not t.is_confirmed() or t.time_since_update > 0:
                continue
            x1, y1, x2, y2 = t.to_ltrb(orig=True)
            conf = t.get_det_conf()
            out.append(Track(track_id=int(t.track_id), x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                             class_name=t.get_det_class() or "xe_may",
                             confidence=float(conf) if conf is not None else 0.0, age=int(t.age)))
        return out

    def timing_detail(self):
        """Tách thời gian để tìm chỗ chậm: cắt ảnh (CPU), GPU, phần ghép cặp của DeepSORT."""
        e = self.embedder
        return {"reid_prep_ms": e.last_prep_ms, "reid_gpu_ms": e.last_gpu_ms, "match_ms": self.match_ms,
                "reid_batch": e.last_batch, "reid_padded": e.last_padded}
