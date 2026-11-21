"""Bước 2 ground truth: gán nhãn SƠ BỘ bằng một model KHÁC model sẽ đánh giá.

- Mặc định yolo11s.pt, imgsz 1280 (models.prelabel.weights, ground_truth.prelabel_imgsz).
  Không dùng YOLOv8n / YOLO11n để nhãn không thiên vị cho hai model được đánh giá.
- Lớp COCO được đổi sang 4 lớp đề tài theo detector.coco_to_class.
- Số thứ tự lớp trong file .txt theo ground_truth.classes:
    0 xe_may, 1 o_to_con, 2 xe_tai, 3 xe_buyt
- Định dạng YOLO: "<lop> <cx> <cy> <w> <h>" chuẩn hóa 0..1. Ảnh không có xe vẫn có file .txt rỗng.
"""
import os
import time

from src.detectors.class_map import load_class_map

EVALUATED_MODELS = ("yolo11n", "yolov8n")


def to_yolo_line(class_id, x1, y1, x2, y2, img_w, img_h):
    """Đổi box pixel (x1,y1,x2,y2) thành dòng YOLO chuẩn hóa, có cắt về trong ảnh."""
    x1, x2 = max(0.0, min(x1, img_w)), max(0.0, min(x2, img_w))
    y1, y2 = max(0.0, min(y1, img_h)), max(0.0, min(y2, img_h))
    w, h = x2 - x1, y2 - y1
    if w <= 1 or h <= 1:
        return None
    cx, cy = (x1 + x2) / 2.0 / img_w, (y1 + y2) / 2.0 / img_h
    return "%d %.6f %.6f %.6f %.6f" % (class_id, cx, cy, w / img_w, h / img_h)


def detections_to_lines(detections, img_w, img_h, class_map, class_names):
    """detections: list (coco_id, conf, x1, y1, x2, y2). Trả về (các dòng YOLO, đếm theo lớp)."""
    lines, counts = [], {}
    for coco_id, _conf, x1, y1, x2, y2 in detections:
        name = class_map.get(int(coco_id))
        if name is None or name not in class_names:
            continue
        line = to_yolo_line(class_names.index(name), x1, y1, x2, y2, img_w, img_h)
        if line:
            lines.append(line)
            counts[name] = counts.get(name, 0) + 1
    return lines, counts


class UltralyticsPredictor(object):
    """Gọi model ultralytics, trả về list (coco_id, conf, x1, y1, x2, y2) cho từng ảnh."""

    def __init__(self, weights, imgsz, conf, iou, coco_ids):
        import torch
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self.coco_ids = sorted(coco_ids)
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.half = self.device == 0

    def __call__(self, image_path):
        result = self.model.predict(source=image_path, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                    classes=self.coco_ids, device=self.device, half=self.half,
                                    verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        return [(int(c), float(p), *map(float, b)) for b, c, p in zip(xyxy, cls, conf)]


def prelabel_images(cfg, rows, frames_dir, labels_dir, predictor=None, log=print):
    """Gán nhãn sơ bộ cho các ảnh trong rows (từ manifest). Trả về (đếm theo lớp, giây/ảnh)."""
    gt = cfg.get("ground_truth") or {}
    class_names = list(gt.get("classes") or ["xe_may", "o_to_con", "xe_tai", "xe_buyt"])
    class_map = load_class_map(cfg)
    if predictor is None:
        weights = (cfg.get("models") or {}).get("prelabel", {}).get("weights")
        if not weights or not os.path.isfile(weights):
            raise IOError("Không thấy model gán nhãn sơ bộ: %s" % weights)
        stem = os.path.splitext(os.path.basename(weights))[0]
        if stem in EVALUATED_MODELS:
            log("  CẢNH BÁO: %s là model sẽ được đánh giá, nhãn sơ bộ sẽ thiên vị model này" % stem)
        log("  Model gán sơ bộ: %s | imgsz %s | conf %s" % (weights, gt.get("prelabel_imgsz", 1280),
                                                             gt.get("prelabel_conf", 0.25)))
        predictor = UltralyticsPredictor(weights, int(gt.get("prelabel_imgsz", 1280)),
                                         float(gt.get("prelabel_conf", 0.25)),
                                         float(config_get_iou(cfg)), class_map.keys())
    os.makedirs(labels_dir, exist_ok=True)
    totals = {name: 0 for name in class_names}
    t0 = time.time()
    for i, row in enumerate(rows):
        image_path = os.path.join(frames_dir, row["image"])
        detections = predictor(image_path)
        lines, counts = detections_to_lines(detections, int(row["width"]), int(row["height"]),
                                            class_map, class_names)
        label_path = os.path.join(labels_dir, os.path.splitext(row["image"])[0] + ".txt")
        with open(label_path, "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        row["n_boxes"] = len(lines)
        for name, n in counts.items():
            totals[name] += n
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            log("  %d/%d ảnh" % (i + 1, len(rows)))
    sec_per_image = (time.time() - t0) / max(len(rows), 1)
    return totals, sec_per_image


def config_get_iou(cfg):
    return (cfg.get("detector") or {}).get("iou", 0.5)
