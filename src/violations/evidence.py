"""Lưu bằng chứng vi phạm: ảnh xe, ảnh toàn cảnh có đánh dấu, một dòng CSV.

Thư mục: violations.evidence_dir/<ten_video>/<thoi_diem_bat_dau_phien>/
    violations.csv
    0001_vuot_den_do_t12_crop.jpg     ảnh xe (box nới rộng 30%, ảnh gốc không vẽ)
    0001_vuot_den_do_t12_scene.jpg    ảnh toàn cảnh: vùng, đèn, box xe tô đỏ + nhãn vi phạm
Cột CSV: id, loai_vi_pham, ten_vi_pham, thoi_diem_video (giây + mm:ss), frame, thoi_gian_thuc, video,
track_id, loai_xe, do_tin_cay, trang_thai_den, bbox, detector, tracker, anh_xe, anh_toan_canh.
"""
import csv
import os
import threading
import time

import cv2

from src.common import config as config_mod

CLASS_LABELS = {"xe_may": "Xe máy", "o_to_con": "Ô tô con", "xe_tai": "Xe tải", "xe_buyt": "Xe buýt"}
CSV_FIELDS = ["id", "loai_vi_pham", "ten_vi_pham", "thoi_diem_video_s", "thoi_diem_video", "frame",
              "thoi_gian_thuc", "video", "track_id", "loai_xe", "ten_loai_xe", "do_tin_cay", "trang_thai_den",
              "bbox", "detector", "tracker", "anh_xe", "anh_toan_canh"]


def fmt_video_time(seconds):
    minutes, sec = divmod(max(seconds, 0.0), 60)
    return "%02d:%05.2f" % (int(minutes), sec)


class EvidenceWriter(object):
    def __init__(self, cfg, source_name, fps, detector_name, tracker_name, session_tag=None):
        base = config_mod.get(cfg, "violations.evidence_dir") or os.path.join(
            config_mod.get(cfg, "paths.output_dir"), "violations")
        stem = os.path.splitext(os.path.basename(source_name))[0]
        self.session_tag = session_tag or time.strftime("%Y%m%d_%H%M%S")
        self.folder = os.path.join(base, stem, self.session_tag)
        self.rel_prefix = "%s/%s" % (stem, self.session_tag)  # đường dẫn tương đối dùng cho web
        self.source_name = source_name
        self.fps = float(fps or 30.0)
        self.detector_name = detector_name
        self.tracker_name = tracker_name
        pad = (cfg.get("violations") or {}).get("crop_padding", 0.3)
        self.pad = float(pad)
        self.records = []
        self._lock = threading.Lock()
        self.csv_path = os.path.join(self.folder, "violations.csv")

    def _ensure_csv(self):
        if not os.path.isdir(self.folder):
            os.makedirs(self.folder, exist_ok=True)
        if not os.path.isfile(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: Excel đọc đúng dấu
                csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    def crop(self, frame, bbox):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        pw, ph = (x2 - x1) * self.pad, (y2 - y1) * self.pad
        x1, y1 = int(max(0, x1 - pw)), int(max(0, y1 - ph))
        x2, y2 = int(min(w, x2 + pw)), int(min(h, y2 + ph))
        return frame[y1:y2, x1:x2]

    def save(self, frame, annotated, event):
        """frame: ảnh gốc; annotated: ảnh đã vẽ cảnh/track (để làm ảnh toàn cảnh)."""
        with self._lock:
            self._ensure_csv()
            vid = len(self.records) + 1
            t_video = event["frame_index"] / self.fps
            name = "%04d_%s_t%d" % (vid, event["type"], event["track_id"])
            crop_name, scene_name = name + "_crop.jpg", name + "_scene.jpg"
            crop = self.crop(frame, event["bbox"])
            if crop.size:
                cv2.imwrite(os.path.join(self.folder, crop_name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            scene_img = annotated.copy()
            x1, y1, x2, y2 = [int(v) for v in event["bbox"]]
            thick = max(2, int(round(scene_img.shape[1] / 450.0)))
            cv2.rectangle(scene_img, (x1, y1), (x2, y2), (0, 0, 255), thick)
            text = "%s #%d %s" % (event["type"].upper(), event["track_id"], fmt_video_time(t_video))
            scale = max(0.5, scene_img.shape[1] / 1600.0)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            ty = max(th + 4, y1 - 6)
            cv2.rectangle(scene_img, (x1, ty - th - 4), (x1 + tw + 4, ty + 3), (0, 0, 255), -1)
            cv2.putText(scene_img, text, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(os.path.join(self.folder, scene_name), scene_img, [cv2.IMWRITE_JPEG_QUALITY, 90])

            row = {"id": vid, "loai_vi_pham": event["type"], "ten_vi_pham": event["label"],
                   "thoi_diem_video_s": round(t_video, 2), "thoi_diem_video": fmt_video_time(t_video),
                   "frame": event["frame_index"], "thoi_gian_thuc": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "video": os.path.basename(self.source_name), "track_id": event["track_id"],
                   "loai_xe": event["class_name"], "ten_loai_xe": CLASS_LABELS.get(event["class_name"], event["class_name"]),
                   "do_tin_cay": event["confidence"], "trang_thai_den": event.get("light_state") or "",
                   "bbox": " ".join(str(v) for v in event["bbox"]), "detector": self.detector_name,
                   "tracker": self.tracker_name, "anh_xe": crop_name, "anh_toan_canh": scene_name}
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:  # BOM chỉ ghi 1 lần ở dòng tiêu đề
                csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)
            record = dict(row, crop_url="%s/%s" % (self.rel_prefix, crop_name),
                          scene_url="%s/%s" % (self.rel_prefix, scene_name))
            self.records.append(record)
            return record
