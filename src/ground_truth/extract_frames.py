"""Bước 1 ground truth: cắt frame rải đều từ các video mới.

- Mỗi video lấy ground_truth.frames_per_video frame, bỏ skip_start_sec giây đầu và skip_end_sec giây cuối.
- Đọc TUẦN TỰ bằng grab() và chỉ giải mã frame cần lấy, nên số frame chính xác tuyệt đối
  (không phụ thuộc độ chính xác của lệnh nhảy frame trong OpenCV).
- Tên ảnh: <ten_video>_f<so_frame 6 chữ số>.jpg, ví dụ video_moi_f000123.jpg
- Ghi manifest.csv: ảnh nào lấy từ video nào, frame số mấy, giây thứ mấy.
"""
import csv
import os

import cv2

from src.common import config as config_mod
from src.common.video_source import list_videos, probe_video


def pick_frame_indices(frame_count, fps, n_frames, skip_start_sec, skip_end_sec):
    """Chọn n_frames chỉ số frame cách đều trong đoạn [đầu + skip_start, cuối - skip_end]."""
    fps = fps if fps and fps > 0 else 30.0
    first = int(round(skip_start_sec * fps))
    last = frame_count - 1 - int(round(skip_end_sec * fps))
    if last < first:  # video quá ngắn: dùng cả video
        first, last = 0, max(frame_count - 1, 0)
    available = last - first + 1
    if n_frames >= available:
        return list(range(first, last + 1))
    if n_frames <= 1:
        return [first + available // 2]
    step = (available - 1) / float(n_frames - 1)
    return sorted(set(int(round(first + i * step)) for i in range(n_frames)))


def image_name(video_path, frame_index, ext="jpg"):
    stem = os.path.splitext(os.path.basename(video_path))[0]
    return "%s_f%06d.%s" % (stem, frame_index, ext)


def extract_video(video_path, out_dir, n_frames, skip_start_sec, skip_end_sec, ext="jpg", jpeg_quality=95):
    """Cắt frame một video. Trả về danh sách dict (image, video, frame_index, time_s, width, height)."""
    info = probe_video(video_path, check_mid=False)
    if not info["opened"]:
        raise IOError("Không mở được video %s" % video_path)
    targets = pick_frame_indices(info["frame_count"], info["fps"], n_frames, skip_start_sec, skip_end_sec)
    target_set = set(targets)
    last_target = targets[-1] if targets else -1
    rows = []
    cap = cv2.VideoCapture(video_path)
    index = -1
    while index < last_target:
        if not cap.grab():          # đọc gói tiếp theo, chưa chuyển sang ảnh
            break
        index += 1
        if index not in target_set:
            continue
        ok, frame = cap.retrieve()  # chỉ giải mã ra ảnh ở frame cần lấy
        if not ok:
            continue
        name = image_name(video_path, index, ext)
        params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if ext in ("jpg", "jpeg") else []
        cv2.imwrite(os.path.join(out_dir, name), frame, params)
        rows.append({"image": name, "video": os.path.basename(video_path), "frame_index": index,
                     "time_s": round(index / (info["fps"] or 30.0), 2),
                     "width": frame.shape[1], "height": frame.shape[0]})
    cap.release()
    return rows


def write_manifest(rows, path):
    fields = ["image", "video", "frame_index", "time_s", "width", "height"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def extract_all(cfg, frames_dir, n_frames=None, video_names=None, log=print):
    """Cắt frame cho mọi video trong videos_dir (hoặc chỉ các video trong video_names)."""
    gt = cfg.get("ground_truth") or {}
    n_frames = int(n_frames or gt.get("frames_per_video", 100))
    skip_start = float(gt.get("skip_start_sec", 2.0))
    skip_end = float(gt.get("skip_end_sec", 1.0))
    ext = str(gt.get("image_format", "jpg")).lower()
    videos = list_videos(config_mod.get(cfg, "paths.videos_dir"), config_mod.get(cfg, "video.extensions"))
    if video_names:
        wanted = set(video_names)
        videos = [v for v in videos if os.path.basename(v) in wanted]
    if not videos:
        raise IOError("Không có video nào trong %s" % config_mod.get(cfg, "paths.videos_dir"))
    os.makedirs(frames_dir, exist_ok=True)
    all_rows = []
    for path in videos:
        rows = extract_video(path, frames_dir, n_frames, skip_start, skip_end, ext)
        log("  %-30s -> %d ảnh" % (os.path.basename(path), len(rows)))
        all_rows.extend(rows)
    return all_rows
