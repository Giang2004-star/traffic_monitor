"""Lệnh ground truth bước 1: ./run.sh gt-extract

Chạy lần lượt: cắt frame -> gán nhãn sơ bộ (yolo11s) -> vẽ ảnh xem trước -> đóng zip phẳng Roboflow.

Thư mục kết quả (ground_truth_dir, mặc định data/ground_truth/):
    frames/            ảnh cắt từ video
    labels_prelabel/   nhãn sơ bộ YOLO .txt
    preview/           ảnh đã vẽ box nhãn sơ bộ (chỉ để xem, không upload)
    manifest.csv       ảnh <-> video, frame, thời điểm, số box sơ bộ
    prelabel_stats.txt thống kê số box theo lớp
    roboflow_upload.zip  FILE NÀY upload lên Roboflow

Tùy chọn:
    --frames N        số frame mỗi video (mặc định ground_truth.frames_per_video)
    --videos a.mp4 b.mp4   chỉ cắt các video này
    --skip-prelabel   chỉ cắt frame, không gán sơ bộ (file .txt rỗng)
    --no-preview      không vẽ ảnh xem trước
"""
import argparse
import os
import shutil
import sys
import time

from src.common import config as config_mod
from src.ground_truth.extract_frames import extract_all
from src.ground_truth.pack_roboflow import build_zip, draw_preview, verify_zip
from src.ground_truth.pre_label import prelabel_images


def gt_paths(cfg):
    root = config_mod.get(cfg, "paths.ground_truth_dir")
    return {"root": root, "frames": os.path.join(root, "frames"),
            "labels": os.path.join(root, "labels_prelabel"), "preview": os.path.join(root, "preview"),
            "manifest": os.path.join(root, "manifest.csv"), "stats": os.path.join(root, "prelabel_stats.txt"),
            "zip": os.path.join(root, "roboflow_upload.zip")}


def run_extract(cfg, n_frames=None, video_names=None, skip_prelabel=False, preview=True,
                predictor=None, log=print):
    paths = gt_paths(cfg)
    class_names = list(config_mod.get(cfg, "ground_truth.classes", ["xe_may", "o_to_con", "xe_tai", "xe_buyt"]))

    # Xóa kết quả cũ của bước 1 (nhãn đã sửa tay nằm trên Roboflow, không bị ảnh hưởng)
    for key in ("frames", "labels", "preview"):
        if os.path.isdir(paths[key]):
            shutil.rmtree(paths[key])
    os.makedirs(paths["root"], exist_ok=True)

    log("[1/4] Cắt frame")
    rows = extract_all(cfg, paths["frames"], n_frames, video_names, log)
    if not rows:
        raise RuntimeError("Không cắt được ảnh nào")

    os.makedirs(paths["labels"], exist_ok=True)
    totals, sec_per_img = {n: 0 for n in class_names}, 0.0
    if skip_prelabel:
        log("[2/4] Bỏ qua gán nhãn sơ bộ (--skip-prelabel), tạo file .txt rỗng")
        for row in rows:
            open(os.path.join(paths["labels"], os.path.splitext(row["image"])[0] + ".txt"), "w").close()
            row["n_boxes"] = 0
    else:
        log("[2/4] Gán nhãn sơ bộ")
        totals, sec_per_img = prelabel_images(cfg, rows, paths["frames"], paths["labels"], predictor, log)

    write_manifest_with_boxes(rows, paths["manifest"])

    if preview:
        log("[3/4] Vẽ ảnh xem trước -> %s" % paths["preview"])
        os.makedirs(paths["preview"], exist_ok=True)
        for row in rows:
            stem = os.path.splitext(row["image"])[0]
            draw_preview(os.path.join(paths["frames"], row["image"]),
                         os.path.join(paths["labels"], stem + ".txt"),
                         os.path.join(paths["preview"], row["image"]), class_names)
    else:
        log("[3/4] Bỏ qua ảnh xem trước")

    log("[4/4] Đóng gói zip phẳng cho Roboflow")
    n_img, n_lbl = build_zip(paths["zip"], paths["frames"], paths["labels"], [r["image"] for r in rows],
                             class_names)
    problems = verify_zip(paths["zip"])

    # Thống kê
    total_boxes = sum(totals.values())
    empty = sum(1 for r in rows if not r.get("n_boxes"))
    lines = ["Thời điểm: %s" % time.strftime("%Y-%m-%d %H:%M:%S"),
             "Số ảnh: %d (từ %d video)" % (len(rows), len({r["video"] for r in rows})),
             "Số box sơ bộ: %d (trung bình %.1f box/ảnh), ảnh không có box: %d"
             % (total_boxes, total_boxes / float(len(rows)), empty)]
    lines += ["  %-9s %d" % (name, totals.get(name, 0)) for name in class_names]
    if not skip_prelabel:
        lines.append("Thời gian gán sơ bộ: %.2f s/ảnh" % sec_per_img)
    lines.append("Zip: %s (%d ảnh, %d file nhãn, %.1f MB)" % (paths["zip"], n_img, n_lbl,
                                                             os.path.getsize(paths["zip"]) / 1e6))
    lines.append("Kiểm tra zip: %s" % ("OK" if not problems else "; ".join(problems)))
    with open(paths["stats"], "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("")
    for line in lines:
        log(line)
    return {"rows": rows, "totals": totals, "zip": paths["zip"], "problems": problems, "n_images": n_img,
            "n_labels": n_lbl}


def write_manifest_with_boxes(rows, path):
    import csv
    fields = ["image", "video", "frame_index", "time_s", "width", "height", "n_boxes"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Ground truth bước 1: cắt frame + gán sơ bộ + zip Roboflow")
    parser.add_argument("--config", default=None)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--videos", nargs="*", default=None)
    parser.add_argument("--skip-prelabel", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()
    cfg = config_mod.load_config(args.config)
    config_mod.ensure_dirs(cfg)
    try:
        result = run_extract(cfg, args.frames, args.videos, args.skip_prelabel, not args.no_preview)
    except (IOError, RuntimeError) as exc:
        print("[FAIL]", exc)
        return 1
    if result["problems"]:
        print("[FAIL] zip có vấn đề, xem dòng 'Kiểm tra zip'")
        return 1
    print("\n[PASS] Xong. Tải file zip về laptop và upload lên Roboflow (README mục 5).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
