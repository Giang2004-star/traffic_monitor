"""Phiên giám sát: một luồng nền đọc video -> xử lý TỪNG frame -> mã hóa JPEG cho web.

- Video file: không bỏ frame. Nếu xử lý nhanh hơn fps gốc thì chờ cho đúng tốc độ
  (monitor.realtime_cap); nếu chậm hơn thì video phát chậm lại nhưng vẫn đủ frame.
- Camera: VideoSource luôn trả frame mới nhất, nên không bị trễ dồn.
"""
import threading
import time

import cv2

from src.common import config as config_mod
from src.common.drawing import resize_max_width
from src.common.video_source import VideoSource
from src.pipeline.frame_pipeline import FramePipeline


class MonitorSession(object):
    def __init__(self, cfg, source_spec, detector_name, tracker_name, logger=None):
        self.cfg = cfg
        self.source_spec = source_spec
        self.detector_name = detector_name
        self.tracker_name = tracker_name
        self.logger = logger
        self.state = "starting"      # starting | loading_model | running | finished | stopped | error
        self.error = None
        self.source_info = {}
        self.frame_index = 0
        self.process_fps = 0.0
        self.started_at = None
        self._stop_event = threading.Event()
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self._thread = None
        self.timing_ms = {}
        self.pipeline = None

    # ---------------- điều khiển ----------------
    def start(self):
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._run, name="monitor-session", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout=3.0):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        if self.state in ("starting", "loading_model", "running"):
            self.state = "stopped"
        with self._cond:
            self._cond.notify_all()

    @property
    def active(self):
        return self.state in ("starting", "loading_model", "running")

    def set_detector(self, name):
        """Đổi detector khi đang chạy (áp dụng từ frame tiếp theo)."""
        self.detector_name = name
        if self.pipeline is not None:
            self.pipeline.request_detector(name)

    # ---------------- luồng xử lý ----------------
    def _run(self):
        source = None
        try:
            source = VideoSource(self.source_spec, self.cfg).open()
            self.source_info = source.describe()
            pipeline = FramePipeline(self.cfg, self.detector_name, self.tracker_name, self.logger, fps=source.fps)
            self.pipeline = pipeline
            self.state = "loading_model"
            pipeline.prepare(source.name)  # nạp detector, tracker, cảnh; lỗi model báo ngay lên web
            mon = self.cfg.get("monitor") or {}
            realtime_cap = bool(mon.get("realtime_cap", True)) and not source.is_camera
            speed = float(mon.get("playback_speed", 1.0) or 1.0)
            frame_interval = 1.0 / (max(source.fps, 1.0) * speed)
            max_width = int(mon.get("stream_max_width", 1280) or 0)
            quality = int(mon.get("jpeg_quality", 80))
            loop_video = bool(config_mod.get(self.cfg, "video.loop", False))
            self.state = "running"
            self._log("info", "Bắt đầu %s (%s)", source.name, self.source_info)

            next_time = time.time()
            ema_dt = None
            while not self._stop_event.is_set():
                t_read = time.time()
                ok, frame = source.read()
                if not ok:
                    if source.is_camera:
                        raise IOError("Mất tín hiệu camera")
                    if loop_video:
                        source.restart()
                        continue
                    self.state = "finished"
                    break
                self.frame_index = source.position
                read_ms = (time.time() - t_read) * 1000.0

                meta = {"frame_index": self.frame_index, "frame_count": source.frame_count,
                        "source": source.name, "source_fps": source.fps, "process_fps": self.process_fps}
                t_proc = time.time()
                vis, _result = pipeline.process(frame, meta)
                proc_ms = (time.time() - t_proc) * 1000.0

                t_enc = time.time()
                vis = resize_max_width(vis, max_width)
                ok_enc, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, quality])
                enc_ms = (time.time() - t_enc) * 1000.0
                if ok_enc:
                    with self._cond:
                        self._jpeg = buf.tobytes()
                        self._seq += 1
                        self._cond.notify_all()

                # FPS xử lý (trung bình trượt), không tính thời gian chờ
                busy = time.time() - t_read
                ema_dt = busy if ema_dt is None else 0.9 * ema_dt + 0.1 * busy
                self.process_fps = 1.0 / max(ema_dt, 1e-6)
                self.timing_ms = dict(pipeline.timing_ms, read=read_ms, process=proc_ms, encode=enc_ms)

                # Giữ tốc độ phát không nhanh hơn video gốc
                if realtime_cap:
                    next_time += frame_interval
                    wait = next_time - time.time()
                    if wait > 0:
                        self._stop_event.wait(wait)
                    else:
                        next_time = time.time()  # chậm hơn thời gian thực: không cố đuổi
        except Exception as exc:  # báo lỗi lên web thay vì làm chết server
            self.state = "error"
            self.error = "%s: %s" % (type(exc).__name__, exc)
            self._log("error", "Phiên giám sát lỗi: %s", exc)
        finally:
            if source is not None:
                source.release()
            if self.state == "running":
                self.state = "stopped"
            with self._cond:
                self._cond.notify_all()
            self._log("info", "Kết thúc phiên: %s, %d frame", self.state, self.frame_index)

    # ---------------- cho web ----------------
    def wait_jpeg(self, last_seq, timeout=1.0):
        """Chờ JPEG mới hơn last_seq. Trả về (seq, jpeg) hoặc (last_seq, None) nếu hết giờ."""
        with self._cond:
            if self._seq == last_seq and self.active:
                self._cond.wait(timeout)
            if self._seq != last_seq and self._jpeg is not None:
                return self._seq, self._jpeg
            return last_seq, None

    def status(self):
        elapsed = time.time() - self.started_at if self.started_at else 0.0
        pipe = self.pipeline
        detector_status, tracker_status = {}, {}
        if pipe is not None:
            detector_status = {"active": pipe.detector_name, "info": pipe.detector_info,
                               "loading": pipe.loading, "error": pipe.detector_error,
                               "counts": pipe.last_counts,
                               "last_switch_ms": round(pipe.last_switch_ms, 1) if pipe.last_switch_ms is not None else None}
            tracker_status = dict(pipe.stats.summary(), name=self.tracker_name,
                                  reid_ms=round(pipe.reid_ms, 1))
            if pipe.tracker is not None and hasattr(pipe.tracker, "timing_detail"):
                tracker_status["detail"] = {k: round(v, 1) for k, v in pipe.tracker.timing_detail().items()}
        scene_status = pipe.scene_rt.status() if (pipe is not None and pipe.scene_rt is not None) else {"loaded": False}
        violation_status = {"enabled": False}
        if pipe is not None:
            engine = pipe.violation_engine
            violation_status = {"enabled": engine is not None, "counts": dict(engine.counts) if engine else {},
                                "total": len(pipe.evidence.records) if pipe.evidence else 0,
                                "reason": None if engine else ("chưa hiệu chỉnh cảnh" if not scene_status.get("loaded")
                                                               else "cần tracker + vạch dừng/vỉa hè")}
        return {"state": self.state, "error": self.error, "source": self.source_spec, "scene": scene_status,
                "violations": violation_status,
                "source_info": self.source_info, "detector_status": detector_status,
                "tracker_status": tracker_status,
                "detector": pipe.detector_name if pipe is not None else self.detector_name,
                "tracker": self.tracker_name, "frame_index": self.frame_index,
                "process_fps": round(self.process_fps, 1), "elapsed_s": round(elapsed, 1),
                "timing_ms": {k: round(v, 1) for k, v in self.timing_ms.items()}}

    def _log(self, level, msg, *args):
        if self.logger is not None:
            getattr(self.logger, level)(msg, *args)
