"""Bước 3 ground truth: đóng gói zip PHẲNG để upload Roboflow, và vẽ ảnh xem trước.

Cấu trúc zip (mọi file nằm ngay gốc zip, không có thư mục con):
    video_moi_f000060.jpg
    video_moi_f000060.txt
    ...
    data.yaml
    classes.txt
Lý do: phiên trước upload dạng images/ + labels/ có lúc Roboflow không nhận nhãn.
"""
import os
import zipfile

import cv2

# Màu BGR cho từng lớp khi vẽ ảnh xem trước
CLASS_COLORS = [(0, 200, 255), (0, 255, 0), (255, 120, 0), (255, 0, 255)]


def data_yaml_text(class_names):
    names = ", ".join("'%s'" % n for n in class_names)
    return ("# Tạo bởi traffic_monitor (gt-extract)\n"
            "train: .\nval: .\n"
            "nc: %d\nnames: [%s]\n" % (len(class_names), names))


def build_zip(zip_path, frames_dir, labels_dir, image_names, class_names):
    """Ghi zip phẳng. Trả về (số ảnh, số file nhãn)."""
    n_img = n_lbl = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in image_names:
            image_path = os.path.join(frames_dir, name)
            label_name = os.path.splitext(name)[0] + ".txt"
            label_path = os.path.join(labels_dir, label_name)
            if not os.path.isfile(image_path):
                continue
            zf.write(image_path, name)
            n_img += 1
            if os.path.isfile(label_path):
                zf.write(label_path, label_name)
                n_lbl += 1
        zf.writestr("data.yaml", data_yaml_text(class_names))
        zf.writestr("classes.txt", "\n".join(class_names) + "\n")
    return n_img, n_lbl


def verify_zip(zip_path):
    """Kiểm tra zip phẳng: không có thư mục con, mỗi ảnh có .txt cùng tên. Trả về list lỗi."""
    problems = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    nested = [n for n in names if "/" in n]
    if nested:
        problems.append("có file trong thư mục con: %s" % nested[:3])
    for required in ("data.yaml", "classes.txt"):
        if required not in names:
            problems.append("thiếu %s" % required)
    stems_img = {os.path.splitext(n)[0] for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))}
    stems_txt = {os.path.splitext(n)[0] for n in names if n.endswith(".txt") and n != "classes.txt"}
    missing = sorted(stems_img - stems_txt)
    if missing:
        problems.append("%d ảnh không có .txt (vd %s)" % (len(missing), missing[:3]))
    return problems


def read_yolo_labels(label_path):
    boxes = []
    if not os.path.isfile(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 5:
                boxes.append((int(parts[0]),) + tuple(float(p) for p in parts[1:]))
    return boxes


def draw_preview(image_path, label_path, out_path, class_names):
    """Vẽ box nhãn sơ bộ lên ảnh để xem nhanh trước khi upload."""
    image = cv2.imread(image_path)
    if image is None:
        return False
    h, w = image.shape[:2]
    for cls, cx, cy, bw, bh in read_yolo_labels(label_path):
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        color = CLASS_COLORS[cls % len(CLASS_COLORS)]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
        label = class_names[cls] if cls < len(class_names) else str(cls)
        cv2.putText(image, label, (x1, max(y1 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    cv2.imwrite(out_path, image)
    return True
