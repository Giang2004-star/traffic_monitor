"""Tạo file zip giống export YOLOv8 của Roboflow để kiểm thử gt-import / eval.

Giống Roboflow ở các điểm hay gây lỗi:
  - Tên ảnh đổi thành <ten_goc>_jpg.rf.<ma>.jpg
  - Chia train / valid / test, mỗi split có images/ và labels/
  - data.yaml có names sắp theo ABC: [o_to_con, xe_buyt, xe_may, xe_tai] (id khác lúc upload)
  - Có README.dataset.txt, README.roboflow.txt
"""
import hashlib
import os
import zipfile

import cv2

ABC_NAMES = ["o_to_con", "xe_buyt", "xe_may", "xe_tai"]


def _resize(img, mode, size):
    """Mô phỏng Preprocessing Resize của Roboflow. Trả về (ảnh, hàm đổi box px gốc -> px ảnh mới)."""
    h, w = img.shape[:2]
    if mode == "stretch":
        sx, sy = size / float(w), size / float(h)
        return cv2.resize(img, (size, size)), lambda b: (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)
    if mode == "letterbox":
        scale = min(size / float(w), size / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        left, top = (size - nw) // 2, (size - nh) // 2
        canvas = cv2.copyMakeBorder(cv2.resize(img, (nw, nh)), top, size - nh - top, left, size - nw - left,
                                    cv2.BORDER_CONSTANT, value=(0, 0, 0))
        return canvas, lambda b: (b[0] * scale + left, b[1] * scale + top, b[2] * scale + left, b[3] * scale + top)
    return img, lambda b: b


def make_export(zip_path, frames_dir, boxes_by_image, with_labels=True, resize=None, size=512):
    """boxes_by_image: {ten_anh.jpg: [(ten_lop, x1, y1, x2, y2)]} (pixel ảnh gốc).
    resize: None | "stretch" | "letterbox" (mô phỏng Roboflow còn bước Resize)."""
    names = sorted(boxes_by_image)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("data.yaml", "train: ../train/images\nval: ../valid/images\ntest: ../test/images\n\n"
                                 "nc: 4\nnames: %s\n\nroboflow:\n  workspace: test\n" % ABC_NAMES)
        zf.writestr("README.dataset.txt", "fake export")
        zf.writestr("README.roboflow.txt", "fake export")
        for i, name in enumerate(names):
            split = "train" if i % 10 < 7 else ("valid" if i % 10 < 9 else "test")
            stem = os.path.splitext(name)[0]
            rf = "%s_jpg.rf.%s" % (stem, hashlib.md5(name.encode()).hexdigest()[:20])
            img = cv2.imread(os.path.join(frames_dir, name))
            oh, ow = img.shape[:2]
            img, tf = _resize(img, resize, size)
            h, w = img.shape[:2]
            zf.writestr("%s/images/%s.jpg" % (split, rf), cv2.imencode(".jpg", img)[1].tobytes())
            if with_labels:
                lines = []
                for cls, x1, y1, x2, y2 in boxes_by_image[name]:
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(ow, x2), min(oh, y2)
                    x1, y1, x2, y2 = tf((x1, y1, x2, y2))
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    lines.append("%d %.6f %.6f %.6f %.6f" % (ABC_NAMES.index(cls), (x1 + x2) / 2 / w,
                                                             (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
                zf.writestr("%s/labels/%s.txt" % (split, rf), "\n".join(lines))
    return zip_path
