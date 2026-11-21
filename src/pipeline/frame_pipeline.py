"""Xử lý một frame: detect -> track -> đọc đèn (cảnh) -> vi phạm -> vẽ -> lưu bằng chứng.

Detector được nạp một lần và giữ trong bộ nhớ đệm DÙNG CHUNG cho mọi phiên (cả web),
nên đổi qua lại giữa YOLOv8n và YOLO11n hay bấm Bắt đầu nhiều lần cũng không nạp lại model
(tránh đầy bộ nhớ GPU). Lần nạp đầu mất vài giây.
"""
import threading
import time

from src.common.drawing import draw_detections, draw_info_bar, draw_tracks
from src.detectors import create_detector
from src.trackers import create_tracker
from src.trackers.stats import TrackStats
from src.scene.runtime import SceneRuntime
from src.violations.evidence import EvidenceWriter
from src.violations.rules import ViolationEngine

LIGHT_TEXT = {"red": "DO", "yellow": "VANG", "green": "XANH", "off": "tat", "unknown": "?", None: "chua hieu chinh"}

# Bộ nhớ đệm detector dùng chung: tên -> detector đã nạp
_DETECTOR_CACHE = {}
_CACHE_LOCK = threading.Lock()


def clear_detector_cache():
    with _CACHE_LOCK:
        _DETECTOR_CACHE.clear()


class FramePipeline(object):
    def __init__(self, cfg, detector_name, tracker_name, logger=None, fps=30.0):
        self.cfg = cfg
        self.fps = fps
        self.tracker = None
        trk_cfg = cfg.get("tracker") or {}
        self.track_enabled = bool(trk_cfg.get("enabled", True))
        self.stats = TrackStats(short_track_frames=trk_cfg.get("short_track_frames", 10),
                                finish_after=trk_cfg.get("finish_after_frames", 30),
                                trail_length=trk_cfg.get("trail_length", 20))
        self.logger = logger
        self.detector_name = detector_name
        self.tracker_name = tracker_name
        self.show_conf = bool((cfg.get("detector") or {}).get("draw_conf", True))
        self.reid_ms = 0.0
        self.scene_rt = None
        self.violation_engine = None
        self.evidence = None
        self.new_violations = []
        self.show_scene = bool((cfg.get("scene") or {}).get("show_overlay", True))
        self._pending_detector = None  # yêu cầu đổi detector từ web (xử lý ở luồng pipeline)
        self._lock = threading.Lock()
        self.detector_error = None
        self.loading = None
        self.last_switch_ms = None   # thời gian của lần đổi detector gần nhất (để hiện lên web)
        self.timing_ms = {"detect": 0.0, "track": 0.0, "scene": 0.0, "draw": 0.0}
        self.last_counts = {}
        self.detector_info = {}

    # ---------------- detector ----------------
    def request_detector(self, name):
        """Gọi từ luồng web: chỉ ghi yêu cầu, việc nạp làm ở luồng xử lý frame."""
        with self._lock:
            self._pending_detector = name

    def _get_detector(self, name):
        with _CACHE_LOCK:
            if name not in _DETECTOR_CACHE:
                self.loading = name
                t0 = time.time()
                try:
                    _DETECTOR_CACHE[name] = create_detector(name, self.cfg)
                finally:
                    self.loading = None
                if self.logger:
                    self.logger.info("Đã nạp %s (%s) trong %.1f s", name,
                                     _DETECTOR_CACHE[name].backend, time.time() - t0)
            return _DETECTOR_CACHE[name]

    def _apply_pending(self):
        with self._lock:
            name, self._pending_detector = self._pending_detector, None
        if name and name != self.detector_name:
            try:
                t0 = time.time()
                self._get_detector(name)
                self.detector_name = name
                self.detector_error = None
                self.last_switch_ms = (time.time() - t0) * 1000.0
            except Exception as exc:  # giữ detector cũ nếu nạp detector mới lỗi
                self.loading = None
                self.detector_error = "Không đổi được sang %s: %s" % (name, exc)
                if self.logger:
                    self.logger.error(self.detector_error)

    def prepare(self, source_name=None):
        """Nạp detector + tạo tracker + nạp cảnh đã hiệu chỉnh (nếu có) cho nguồn video."""
        if source_name:
            self.scene_rt = SceneRuntime(self.cfg, source_name)
            self.evidence = EvidenceWriter(self.cfg, source_name, self.fps, self.detector_name, self.tracker_name)
        detector = self._get_detector(self.detector_name)
        self.detector_info = detector.info()
        # Nạp sẵn các detector còn lại để đổi qua lại khi đang chạy không bị khựng
        if bool((self.cfg.get("detector") or {}).get("preload_all", True)):
            for name in (self.cfg.get("detector") or {}).get("options", []):
                if name != self.detector_name:
                    try:
                        self._get_detector(name)
                    except Exception as exc:  # detector phụ lỗi thì vẫn chạy detector chính
                        self.detector_error = "Không nạp sẵn được %s: %s" % (name, exc)
        if self.track_enabled:
            self.tracker = create_tracker(self.tracker_name, self.cfg, self.fps)
        self._rebuild_engine()

    def _rebuild_engine(self):
        """Vi phạm cần tracker + cảnh đã hiệu chỉnh (vạch dừng và/hoặc vỉa hè)."""
        self.violation_engine = None
        if self.tracker is not None and self.scene_rt is not None and self.scene_rt.loaded:
            engine = ViolationEngine(self.cfg, self.scene_rt.scene)
            if engine.ready:
                self.violation_engine = engine

    # ---------------- xử lý frame ----------------
    def process(self, frame, meta):
        """Nhận frame BGR + thông tin, trả về (ảnh để hiển thị, kết quả)."""
        self._apply_pending()
        detector = self._get_detector(self.detector_name)
        self.detector_info = detector.info()

        # Ngưỡng detect theo tracker: ByteTrack cần cả box điểm thấp (0.1), DeepSORT dùng conf thường
        det_conf = self.tracker.detector_conf if self.tracker is not None else None
        detections = detector.detect(frame, conf=det_conf)
        self.timing_ms["detect"] = detector.last_time_ms

        # Cảnh: đọc trạng thái đèn
        t_scene = time.time()
        light_state = light_raw = None
        if self.scene_rt is not None:
            if self.scene_rt.maybe_reload():
                self._rebuild_engine()  # cảnh vừa được sửa trên web
            self.scene_rt.update(frame)
            light_state = self.scene_rt.main_light_state
            light_raw = self.scene_rt.main_light_raw
        self.timing_ms["scene"] = (time.time() - t_scene) * 1000.0

        tracks = []
        if self.tracker is not None:
            t_trk = time.time()
            tracks = self.tracker.update(detections, frame)
            self.timing_ms["track"] = (time.time() - t_trk) * 1000.0
            self.reid_ms = getattr(self.tracker, "reid_ms", 0.0)
            self.stats.update(tracks, meta["frame_index"])

        # Vi phạm
        events = []
        if self.violation_engine is not None:
            events = self.violation_engine.update(tracks, meta["frame_index"], light_state, light_raw)

        t0 = time.time()
        counts = {}
        for obj in (tracks if self.tracker is not None else detections):
            counts[obj.class_name] = counts.get(obj.class_name, 0) + 1
        self.last_counts = counts

        vis = frame.copy()
        if self.scene_rt is not None and self.scene_rt.loaded and self.show_scene:
            self.scene_rt.draw(vis)
        if self.tracker is not None:
            alerts = self.violation_engine.violators() if self.violation_engine is not None else None
            draw_tracks(vis, tracks, self.stats.trails, self.show_conf, alerts)
        else:
            draw_detections(vis, detections, self.show_conf)
        total = meta.get("frame_count") or 0
        position = "f %d/%d" % (meta["frame_index"], total) if total else "f %d" % meta["frame_index"]
        summary = self.stats.summary()
        lines = [
            "%s | %.0f fps (goc %.0f) | det %.1f ms | trk %.1f ms" % (
                position, meta.get("process_fps", 0.0), meta.get("source_fps", 0.0),
                detector.last_time_ms, self.timing_ms["track"]),
            "%s[%s] + %s | ID %d" % (self.detector_name, detector.backend,
                                    self.tracker_name if self.tracker is not None else "-", summary["unique_ids"]),
            "may %d oto %d tai %d buyt %d | den: %s" % (
                counts.get("xe_may", 0), counts.get("o_to_con", 0), counts.get("xe_tai", 0),
                counts.get("xe_buyt", 0), LIGHT_TEXT.get(light_state, "chua hieu chinh")),
        ]
        if self.violation_engine is not None:
            vc = self.violation_engine.counts
            lines.append("VI PHAM: vuot do %d | de vach %d | via he %d" % (
                vc["vuot_den_do"], vc["de_vach"], vc["len_via_he"]))
        draw_info_bar(vis, lines)
        self.timing_ms["draw"] = (time.time() - t0) * 1000.0

        # Lưu bằng chứng (ảnh xe từ frame gốc, ảnh toàn cảnh từ ảnh đã vẽ)
        self.new_violations = []
        if events and self.evidence is not None:
            self.evidence.detector_name = self.detector_name  # detector có thể đã đổi giữa chừng
            for event in events:
                self.new_violations.append(self.evidence.save(frame, vis, event))
        result = {"detections": detections, "tracks": tracks, "violations": self.new_violations,
                  "traffic_light": light_state}
        return vis, result
