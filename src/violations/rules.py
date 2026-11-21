"""Luật phát hiện vi phạm, dựa trên điểm tiếp đất của xe (giữa cạnh dưới box) và cảnh đã hiệu chỉnh.

Khoảng cách có dấu tới vạch dừng s (dương = phía xe đi tới), nửa bề dày dải vạch half
= độ dày vạch / 2 + lề (scene.zones.overlap_margin_px):
    s >  half   -> "before"  (trước vạch, trong làn chờ)
    |s| <= half -> "on_line" (đang đè lên dải vạch dừng)
    s < -half   -> "after"   (đã qua hết vạch)

1. VƯỢT ĐÈN ĐỎ (vuot_den_do): xe ở "before" (trước vạch) trong lúc đèn đã ĐỎ, sau đó đi qua hết dải vạch
   ("after") khi đèn vẫn ĐỎ. Xe đã nằm trên vạch lúc đèn vừa chuyển đỏ rồi đi tiếp KHÔNG bị tính.
   "Đèn đỏ" = trạng thái đã lọc ổn định VÀ màu đọc ở chính frame đó đều đỏ (tránh trễ của bộ lọc lúc
   đèn vừa chuyển xanh). Đèn VÀNG bỏ qua (theo lựa chọn của bạn). Xe xuất hiện lần đầu đã ở "after"
   (hướng khác) không xét.
2. DỪNG ĐÈ VẠCH (de_vach): khi đèn đỏ, xe ở "on_line" và gần như đứng yên >= stop_frames frame liên tiếp.
3. LÊN VỈA HÈ (len_via_he): xe đã từng ở mặt đường (ngoài vỉa hè), sau đó điểm tiếp đất nằm trong đa
   giác vỉa hè >= min_frames_on_sidewalk frame liên tiếp. Xe đỗ sẵn trên vỉa hè (chưa từng ở mặt đường)
   không bị tính.
Mỗi xe chỉ ghi MỘT lần cho mỗi loại vi phạm.

Độ tin cậy (heuristic, ghi rõ trong báo cáo): trung bình độ tin cậy detect của track trong 10 frame gần
nhất. Chưa tính độ chắc chắn của đèn hay vùng (các điều kiện luật đã là điều kiện bắt buộc).
"""
from collections import deque

import numpy as np

from src.scene.geometry import point_in_polygon, signed_distance

VIOLATION_LABELS = {"vuot_den_do": "Vượt đèn đỏ", "de_vach": "Dừng đè vạch", "len_via_he": "Lên vỉa hè"}


class _TrackMemory(object):
    def __init__(self):
        self.zones = deque(maxlen=60)       # vị trí so với vạch dừng ở các frame gần đây
        self.seen_before_line = False
        self.before_during_red = False     # lần gần nhất ở "before" thì đèn có đang đỏ không
        self.seen_on_road = False
        self.sidewalk_run = 0
        self.line_still_run = 0
        self.points = deque(maxlen=30)
        self.confs = deque(maxlen=10)
        self.inside_window = deque(maxlen=30)
        self.reported = set()


class ViolationEngine(object):
    def __init__(self, cfg, scene):
        vcfg = cfg.get("violations") or {}
        zcfg = ((cfg.get("scene") or {}).get("zones") or {})
        self.scene = scene or {}
        self.red_cfg = vcfg.get("red_light") or {}
        self.sw_cfg = vcfg.get("sidewalk") or {}
        self.line_cfg = vcfg.get("stop_on_line") or {}
        self.red_enabled = bool(self.red_cfg.get("enabled", True))
        self.sw_enabled = bool(self.sw_cfg.get("enabled", True))
        self.line_enabled = bool(self.line_cfg.get("enabled", True))
        self.sw_min_frames = int(self.sw_cfg.get("min_frames_on_sidewalk", 8))
        self.sw_need_road = bool(self.sw_cfg.get("require_entry_from_road", True))
        self.line_stop_frames = int(self.line_cfg.get("stop_frames", 15))
        self.line_still_px = float(self.line_cfg.get("still_px", 3.0))
        sl = self.scene.get("stop_line")
        self.stop_line = sl
        self.approach = float(self.scene.get("approach_side") or 1)
        self.half = (float(sl.get("thickness", 6) or 6) / 2.0 + float(zcfg.get("overlap_margin_px", 4))) if sl else 0.0
        self.sidewalks = [sw["polygon"] for sw in (self.scene.get("sidewalks") or []) if len(sw.get("polygon", [])) >= 3]
        self.memory = {}
        self.counts = {k: 0 for k in VIOLATION_LABELS}

    @property
    def ready(self):
        return bool(self.stop_line) or bool(self.sidewalks)

    def _line_zone(self, point):
        p1, p2 = self.stop_line["p1"], self.stop_line["p2"]
        d = np.asarray(p2, dtype=float) - np.asarray(p1, dtype=float)
        length2 = float(np.dot(d, d)) or 1.0
        u = float(np.dot(np.asarray(point, dtype=float) - np.asarray(p1, dtype=float), d)) / length2
        if u < -0.1 or u > 1.1:  # ngoài phạm vi hai đầu vạch (xe ở hướng khác)
            return "outside"
        s = signed_distance(point, p1, p2) * self.approach
        if s > self.half:
            return "before"
        if s >= -self.half:
            return "on_line"
        return "after"

    def update(self, tracks, frame_index, light_state, light_raw=None):
        """Trả về danh sách sự kiện vi phạm MỚI ở frame này.
        light_state: trạng thái đèn chính đã lọc; light_raw: màu đọc ở frame này (None = không có)."""
        events = []
        red_now = light_state == "red" and light_raw in (None, "red")
        alive = set()
        for t in tracks:
            alive.add(t.track_id)
            mem = self.memory.setdefault(t.track_id, _TrackMemory())
            point = t.bottom_center
            mem.points.append(point)
            mem.confs.append(t.confidence)
            conf = float(np.mean(mem.confs)) if mem.confs else t.confidence

            # ----- vạch dừng: vượt đèn đỏ + dừng đè vạch -----
            if self.stop_line:
                zone = self._line_zone(point)
                prev = mem.zones[-1] if mem.zones else None
                mem.zones.append(zone)
                if zone in ("before", "on_line"):
                    mem.seen_before_line = True
                if zone == "before":
                    mem.before_during_red = red_now
                if (self.red_enabled and zone == "after" and prev in ("before", "on_line")
                        and mem.before_during_red and red_now
                        and "vuot_den_do" not in mem.reported):
                    events.append(self._event(t, "vuot_den_do", frame_index, light_state, conf))
                    mem.reported.add("vuot_den_do")
                moved = (np.hypot(mem.points[-1][0] - mem.points[-2][0], mem.points[-1][1] - mem.points[-2][1])
                         if len(mem.points) >= 2 else 0.0)
                if zone == "on_line" and red_now and moved <= self.line_still_px:
                    mem.line_still_run += 1
                else:
                    mem.line_still_run = 0
                if (self.line_enabled and mem.line_still_run >= self.line_stop_frames
                        and "de_vach" not in mem.reported):
                    events.append(self._event(t, "de_vach", frame_index, light_state, conf))
                    mem.reported.add("de_vach")

            # ----- vỉa hè -----
            if self.sidewalks:
                inside = any(point_in_polygon(point, poly) for poly in self.sidewalks)
                mem.inside_window.append(inside)
                if inside:
                    mem.sidewalk_run += 1
                else:
                    mem.sidewalk_run = 0
                    mem.seen_on_road = True
                if (self.sw_enabled and mem.sidewalk_run >= self.sw_min_frames
                        and (mem.seen_on_road or not self.sw_need_road)
                        and "len_via_he" not in mem.reported):
                    events.append(self._event(t, "len_via_he", frame_index, light_state, conf))
                    mem.reported.add("len_via_he")

        # Dọn bộ nhớ track đã mất lâu (giữ những track còn trong danh sách gần đây)
        if len(self.memory) > 500:
            for tid in [k for k in self.memory if k not in alive][: len(self.memory) - 300]:
                del self.memory[tid]
        for e in events:
            self.counts[e["type"]] += 1
        return events

    def violators(self):
        """{track_id: [loại vi phạm]} để tô đỏ xe trên video."""
        return {tid: sorted(m.reported) for tid, m in self.memory.items() if m.reported}

    @staticmethod
    def _event(track, vtype, frame_index, light_state, conf):
        return {"type": vtype, "label": VIOLATION_LABELS[vtype], "track_id": track.track_id,
                "class_name": track.class_name, "frame_index": frame_index, "light_state": light_state,
                "confidence": round(float(conf), 3),
                "bbox": [round(track.x1, 1), round(track.y1, 1), round(track.x2, 1), round(track.y2, 1)],
                "ground_point": [round(track.bottom_center[0], 1), round(track.bottom_center[1], 1)]}
