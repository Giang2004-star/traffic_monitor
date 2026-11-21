"""Detector YOLO (dùng cho cả YOLOv8n và YOLO11n) qua thư viện ultralytics.

- Ưu tiên file TensorRT .engine (FP16, imgsz 640 đã build sẵn). Lỗi thì tự chuyển sang .pt.
- Chỉ giữ 4 lớp COCO: motorcycle(3), car(2), bus(5), truck(7), đổi tên theo detector.coco_to_class.
- Đo thời gian mỗi lần detect (gồm tiền xử lý + suy luận + hậu xử lý).
"""
import os
import time

import numpy as np

from src.detectors.base import BaseDetector, Detection
from src.detectors.class_map import load_class_map

# Tên lớp COCO mong đợi, dùng để kiểm tra model có đúng là model COCO không
EXPECTED_COCO_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class YoloDetector(BaseDetector):
    def __init__(self, name, cfg):
        super(YoloDetector, self).__init__(cfg)
        self.name = name
        det_cfg = cfg.get("detector") or {}
        self.model_cfg = (cfg.get("models") or {}).get(name) or {}
        self.imgsz = int(det_cfg.get("imgsz", 640))
        self.conf = float(det_cfg.get("conf", 0.25))
        self.iou = float(det_cfg.get("iou", 0.5))
        self.max_det = int(det_cfg.get("max_det", 300))
        self.prefer_engine = bool(det_cfg.get("prefer_engine", True))
        self.class_map = load_class_map(cfg)
        self.coco_ids = sorted(self.class_map.keys())
        self.model = None
        self.model_path = None
        self.device = None
        self.half = False
        self.load_errors = []
        self.last_speed = {}   # ms tiền xử lý / suy luận / hậu xử lý do ultralytics đo
        self.warning = None

    # ------------------------------------------------------------------
    def load(self):
        """Nạp model: thử .engine trước, rồi .pt. Báo lỗi rõ nếu cả hai đều hỏng."""
        import torch
        from ultralytics import YOLO

        self.device = 0 if torch.cuda.is_available() else "cpu"
        candidates = []
        engine, weights = self.model_cfg.get("engine"), self.model_cfg.get("weights")
        if self.prefer_engine and engine:
            candidates.append(("engine", engine))
        if weights:
            candidates.append(("pt", weights))
        if not self.prefer_engine and engine:
            candidates.append(("engine", engine))

        self.load_errors = []
        for backend, path in candidates:
            if not os.path.isfile(path):
                self.load_errors.append("%s: không có file %s" % (backend, path))
                continue
            try:
                model = YOLO(path, task="detect")
                self.model, self.backend, self.model_path = model, backend, path
                # .pt chạy FP16 trên GPU; .engine đã cố định độ chính xác lúc build
                self.half = backend == "pt" and self.device == 0
                self._warmup()
                self._check_class_names()
                return self
            except Exception as exc:  # engine sai phiên bản TensorRT, file hỏng...
                self.load_errors.append("%s (%s): %s" % (backend, path, exc))
                self.model = None
        raise RuntimeError("Không nạp được %s. %s" % (self.name, " | ".join(self.load_errors)))

    def _warmup(self):
        """Chạy thử vài lần với ảnh đen để lần detect đầu tiên không bị chậm."""
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        for _ in range(3):
            self._predict(dummy)

    def _check_class_names(self):
        names = getattr(self.model, "names", None) or {}
        wrong = [i for i, n in EXPECTED_COCO_NAMES.items() if names.get(i) != n]
        if not wrong:
            return
        generic = all(str(names.get(i, "")).startswith("class") for i in EXPECTED_COCO_NAMES)
        if generic:
            # Engine không lưu tên lớp: GIẢ ĐỊNH thứ tự lớp là COCO (đúng với engine export từ yolo*n.pt)
            self.warning = "Engine không có tên lớp, giả định thứ tự COCO"
            return
        raise RuntimeError("Model không phải COCO (lớp %s = %s)" % (wrong, [names.get(i) for i in wrong]))

    def _predict(self, frame, conf=None):
        conf = self.conf if conf is None else conf
        return self.model.predict(source=frame, imgsz=self.imgsz, conf=conf, iou=self.iou,
                                  classes=self.coco_ids, device=self.device, half=self.half,
                                  max_det=self.max_det, verbose=False)[0]

    # ------------------------------------------------------------------
    def detect(self, frame, conf=None):
        """conf: ngưỡng cho lần gọi này (ByteTrack cần ngưỡng thấp 0.1); None = detector.conf trong config."""
        if self.model is None:
            raise RuntimeError("Detector %s chưa được nạp" % self.name)
        t0 = time.time()
        result = self._predict(frame, conf)
        detections = []
        boxes = result.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            conf = boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c, p in zip(xyxy, cls, conf):
                name = self.class_map.get(int(c))
                if name is None:
                    continue
                detections.append(Detection(float(x1), float(y1), float(x2), float(y2), float(p), name, int(c)))
        self.last_time_ms = (time.time() - t0) * 1000.0
        self.last_speed = dict(getattr(result, "speed", {}) or {})
        return detections

    def info(self):
        return {"name": self.name, "backend": self.backend, "path": self.model_path,
                "device": str(self.device), "imgsz": self.imgsz, "conf": self.conf, "warning": self.warning}
