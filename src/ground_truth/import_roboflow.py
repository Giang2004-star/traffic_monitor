"""Ground truth bước 2: nhập file zip export từ Roboflow: ./run.sh gt-import <file.zip>

Kiểm tra (phiên trước từng export nhầm định dạng chỉ có ảnh, không có nhãn):
  - zip phải có data.yaml có danh sách names.
  - phải có file .txt nhãn; ảnh nào thiếu .txt thì báo (ảnh không có xe vẫn phải có .txt rỗng).
Gộp mọi split (train / valid / test) vì ở đây chỉ dùng để ĐÁNH GIÁ, không huấn luyện.
Ánh xạ lớp THEO TÊN: Roboflow sắp tên lớp theo ABC (o_to_con, xe_buyt, xe_may, xe_tai) nên id trong
export khác id lúc upload (xe_may, o_to_con, xe_tai, xe_buyt). Lớp lạ (không thuộc 4 lớp) bị bỏ và báo.
Tên ảnh: Roboflow đổi "video_moi_f000060.jpg" thành "video_moi_f000060_jpg.rf.<mã>.jpg" -> tách lại tên gốc
để biết ảnh thuộc video nào, frame nào.

Kết quả: ground_truth_dir/gt/
    images/<ten_goc>.jpg   (ảnh gốc từ frames/ nếu còn, không thì ảnh trong export)
    labels/<ten_goc>.txt   (id lớp theo ground_truth.classes)
    gt_manifest.csv        (ảnh, video, frame, split, số box, file trong export)
    import_report.txt
"""
import argparse
import csv
import io
import os
import re
import shutil
import sys
import time
import zipfile

import cv2
import numpy as np
import yaml

from src.common import config as config_mod

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
RF_NAME = re.compile(r"^(?P<stem>.+?)_(?:jpg|jpeg|png|bmp)\.rf\.[0-9a-zA-Z]+$")
FRAME_NAME = re.compile(r"^(?P<video>.+)_f(?P<frame>\d+)$")
SPLITS = ("train", "valid", "val", "test")


def original_stem(filename):
    """'video_moi_f000060_jpg.rf.abc.jpg' -> 'video_moi_f000060'."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    match = RF_NAME.match(stem)
    return match.group("stem") if match else stem


def detect_resize(orig, export_img):
    """Đoán Roboflow đã resize ảnh kiểu gì bằng cách so ảnh export với ảnh gốc.

    Trả về (kiểu, tham số, sai số): kiểu "stretch" (kéo giãn) hoặc "letterbox" (thu nhỏ giữ tỉ lệ + viền);
    tham số của letterbox = (tỉ lệ, lề trái, lề trên). Sai số = trung bình |chênh lệch| điểm ảnh (0..255).
    """
    eh, ew = export_img.shape[:2]
    oh, ow = orig.shape[:2]
    small = lambda img: cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)  # noqa: E731
    stretch = cv2.resize(orig, (ew, eh), interpolation=cv2.INTER_AREA)
    err_stretch = float(np.abs(small(stretch) - small(export_img)).mean())
    scale = min(ew / float(ow), eh / float(oh))
    nw, nh = int(round(ow * scale)), int(round(oh * scale))
    left, top = (ew - nw) // 2, (eh - nh) // 2
    content = export_img[top:top + nh, left:left + nw]
    err_letter = 1e9
    if content.size:
        resized = cv2.resize(orig, (nw, nh), interpolation=cv2.INTER_AREA)
        err_letter = float(np.abs(cv2.resize(resized, (128, 64)).astype(np.float32)
                                  - cv2.resize(content, (128, 64)).astype(np.float32)).mean())
    if err_stretch <= err_letter:
        return "stretch", None, err_stretch
    return "letterbox", (scale, left, top), err_letter


def convert_letterbox_label(cx, cy, w, h, export_size, orig_size, params):
    """Nhãn chuẩn hóa theo ảnh letterbox -> chuẩn hóa theo ảnh gốc."""
    ew, eh = export_size
    ow, oh = orig_size
    scale, left, top = params
    x = (cx * ew - left) / scale
    y = (cy * eh - top) / scale
    return x / ow, y / oh, w * ew / scale / ow, h * eh / scale / oh


def parse_frame(stem):
    match = FRAME_NAME.match(stem)
    if not match:
        return "", -1
    return match.group("video"), int(match.group("frame"))


def _split_of(path):
    parts = path.replace("\\", "/").split("/")
    for p in parts:
        if p.lower() in SPLITS:
            return "valid" if p.lower() == "val" else p.lower()
    return "-"


class ImportError_(Exception):
    pass


def read_export(zip_path):
    """Đọc zip export: trả về (names, danh sách ảnh {key, stem, split, image_member, label_member})."""
    if not os.path.isfile(zip_path):
        raise ImportError_("Không tìm thấy file: %s (kiểm tra đường dẫn, chạy: ls -l %s)" % (zip_path, zip_path))
    if not zipfile.is_zipfile(zip_path):
        raise ImportError_("Không phải file zip hợp lệ: %s (file chép chưa xong hoặc là trang HTML)" % zip_path)
    zf = zipfile.ZipFile(zip_path)
    members = [m for m in zf.namelist() if not m.endswith("/") and "__MACOSX" not in m]
    yamls = [m for m in members if os.path.basename(m).lower() == "data.yaml"]
    if not yamls:
        raise ImportError_("Zip không có data.yaml -> có thể export nhầm định dạng. "
                           "Trên Roboflow chọn Export -> YOLOv8 (hoặc YOLOv11) -> Download zip to computer.")
    data = yaml.safe_load(zf.read(sorted(yamls, key=len)[0]).decode("utf-8")) or {}
    names = data.get("names")
    if isinstance(names, dict):  # dạng {0: name, 1: name}
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    if not names:
        raise ImportError_("data.yaml không có danh sách names")
    labels = {}
    images = []
    for m in members:
        base = os.path.basename(m)
        ext = os.path.splitext(base)[1].lower()
        if ext == ".txt" and base.lower() not in ("classes.txt", "readme.txt") and not base.lower().startswith("readme"):
            labels[(_split_of(m), os.path.splitext(base)[0])] = m
        elif ext in IMAGE_EXTS:
            images.append(m)
    if not labels:
        raise ImportError_("Zip có %d ảnh nhưng KHÔNG có file nhãn .txt -> export nhầm định dạng "
                           "(chỉ có ảnh). Export lại với định dạng YOLOv8." % len(images))
    items = []
    for m in images:
        split = _split_of(m)
        key = os.path.splitext(os.path.basename(m))[0]
        items.append({"key": key, "stem": original_stem(m), "split": split, "image_member": m,
                      "label_member": labels.get((split, key))})
    return zf, list(names), items


def import_export(cfg, zip_path, log=print):
    gt_cfg = cfg.get("ground_truth") or {}
    classes = list(gt_cfg.get("classes") or ["xe_may", "o_to_con", "xe_tai", "xe_buyt"])
    root = config_mod.get(cfg, "paths.ground_truth_dir")
    frames_dir = os.path.join(root, "frames")
    out_dir = os.path.join(root, "gt")
    zf, names, items = read_export(zip_path)

    # Ánh xạ THEO TÊN: id trong export -> id của project
    id_map, unknown = {}, []
    for i, name in enumerate(names):
        key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
        if key in classes:
            id_map[i] = classes.index(key)
        else:
            unknown.append(str(name))
    log("Lớp trong export (theo thứ tự id): %s" % names)
    log("Ánh xạ theo tên -> project: %s" % {names[i]: classes[j] for i, j in id_map.items()})
    if unknown:
        log("CẢNH BÁO: lớp không thuộc 4 lớp đề tài, bị bỏ: %s" % unknown)

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(os.path.join(out_dir, "images"))
    os.makedirs(os.path.join(out_dir, "labels"))

    rows, missing_label, dup, size_warn = [], [], [], []
    resize_counts, no_frame = {}, 0
    counts = {c: 0 for c in classes}
    dropped = 0
    seen = set()
    for item in sorted(items, key=lambda x: (x["stem"], x["split"])):
        stem = item["stem"]
        if stem in seen:  # cùng ảnh xuất hiện 2 lần (vd. augmentation): giữ bản đầu
            dup.append(item["key"])
            continue
        seen.add(stem)
        if item["label_member"] is None:
            missing_label.append(item["key"])
            continue
        # Ảnh: ưu tiên frame gốc (đúng điểm ảnh lúc cắt). Nếu Roboflow đã resize (vd. 512x512) thì tự nhận
        # ra kiểu resize và đưa nhãn về ảnh gốc; KHÔNG đánh giá trên ảnh đã bị kéo méo.
        image_name = stem + ".jpg"
        dst_img = os.path.join(out_dir, "images", image_name)
        export_bytes = zf.read(item["image_member"])
        export_img = cv2.imdecode(np.frombuffer(export_bytes, np.uint8), cv2.IMREAD_COLOR)
        src_frame = os.path.join(frames_dir, image_name)
        orig = cv2.imread(src_frame) if os.path.isfile(src_frame) else None
        source, resize_kind, letter = "export", "none", None
        if orig is not None and export_img is not None:
            if orig.shape[:2] == export_img.shape[:2]:
                source = "frames"
            else:
                resize_kind, letter, err = detect_resize(orig, export_img)
                if err <= 25:
                    source = "frames"
                    resize_counts[resize_kind] = resize_counts.get(resize_kind, 0) + 1
                else:
                    size_warn.append("%s: export %dx%d không khớp ảnh gốc %dx%d (sai số %.0f) -> dùng ảnh export"
                                     % (stem, export_img.shape[1], export_img.shape[0], orig.shape[1], orig.shape[0], err))
                    resize_kind = "none"
        elif orig is None:
            no_frame += 1

        lines_out = []
        for line in zf.read(item["label_member"]).decode("utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            if len(parts) > 5:  # nhãn dạng đa giác (segmentation): đổi sang box bao
                pts = np.array([float(v) for v in parts[1:]]).reshape(-1, 2)
                x1, y1 = pts.min(axis=0)
                x2, y2 = pts.max(axis=0)
                parts = [parts[0], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
            if cls not in id_map:
                dropped += 1
                continue
            cx, cy, w, h = [float(v) for v in parts[1:5]]
            if source == "frames" and resize_kind == "letterbox":
                cx, cy, w, h = convert_letterbox_label(cx, cy, w, h, (export_img.shape[1], export_img.shape[0]),
                                                       (orig.shape[1], orig.shape[0]), letter)
            lines_out.append("%d %.6f %.6f %.6f %.6f" % (id_map[cls], cx, cy, w, h))
            counts[classes[id_map[cls]]] += 1

        if source == "frames":
            shutil.copyfile(src_frame, dst_img)
        else:
            with open(dst_img, "wb") as f:
                f.write(export_bytes if item["image_member"].lower().endswith((".jpg", ".jpeg"))
                        else cv2.imencode(".jpg", export_img)[1].tobytes())
        with open(os.path.join(out_dir, "labels", stem + ".txt"), "w") as f:
            f.write("\n".join(lines_out) + ("\n" if lines_out else ""))
        video, frame = parse_frame(stem)
        rows.append({"image": image_name, "video": video, "frame": frame, "split": item["split"],
                     "n_boxes": len(lines_out), "image_source": source, "roboflow_resize": resize_kind,
                     "export_file": os.path.basename(item["image_member"])})

    with open(os.path.join(out_dir, "gt_manifest.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["image"])
        writer.writeheader()
        writer.writerows(rows)

    report = ["Thời điểm: %s" % time.strftime("%Y-%m-%d %H:%M:%S"), "File: %s" % zip_path,
              "Lớp export: %s" % names, "Ảnh nhập: %d (từ %s)" % (len(rows), ", ".join(sorted({r['split'] for r in rows}))),
              "Ảnh lấy từ frames/ gốc: %d, từ export: %d" % (sum(r["image_source"] == "frames" for r in rows),
                                                          sum(r["image_source"] == "export" for r in rows)),
              "Box theo lớp: %s (tổng %d)" % (counts, sum(counts.values())),
              "Roboflow đã resize: %s" % (", ".join("%s %d ảnh" % kv for kv in resize_counts.items()) or "không")
              + (" -> nhãn đã đưa về ảnh gốc, đánh giá trên ảnh gốc (không cần export lại)" if resize_counts else ""),
              "Ảnh không có xe (.txt rỗng): %d" % sum(r["n_boxes"] == 0 for r in rows),
              "Video: %s" % sorted({r["video"] for r in rows if r["video"]})]
    if no_frame:
        report.append("CẢNH BÁO: %d ảnh không còn frame gốc trong frames/ -> dùng ảnh export (nếu bị resize thì "
                      "kết quả đánh giá kém chính xác; chạy lại ./run.sh gt-extract KHÔNG được vì sẽ đổi frame)" % no_frame)
    if missing_label:
        report.append("CẢNH BÁO: %d ảnh không có file .txt (bị bỏ): %s" % (len(missing_label), missing_label[:5]))
    if dup:
        report.append("CẢNH BÁO: %d ảnh trùng tên gốc (augmentation?), chỉ giữ 1 bản" % len(dup))
    if dropped:
        report.append("CẢNH BÁO: bỏ %d box thuộc lớp lạ %s" % (dropped, unknown))
    report += ["CẢNH BÁO: " + w for w in size_warn[:5]]
    if sum(counts.values()) == 0:
        report.append("LỖI: không có box nào -> kiểm tra lại export")
    with open(os.path.join(out_dir, "import_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    for line in report:
        log(line)
    ok = bool(rows) and sum(counts.values()) > 0 and len(missing_label) < max(1, len(items) // 2)
    return ok, out_dir


def main():
    parser = argparse.ArgumentParser(description="Nhập file export Roboflow (YOLOv8/YOLOv11)")
    parser.add_argument("zip_path")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = config_mod.load_config(args.config)
    config_mod.ensure_dirs(cfg)
    try:
        ok, out_dir = import_export(cfg, os.path.expanduser(args.zip_path))
    except ImportError_ as exc:
        print("[FAIL] %s" % exc)
        return 1
    print("\n[%s] Ground truth ở %s. Chạy tiếp: ./run.sh eval" % ("PASS" if ok else "FAIL", out_dir))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
