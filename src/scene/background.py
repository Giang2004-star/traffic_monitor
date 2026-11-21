"""Ảnh nền trung vị: lấy N frame rải đều, mỗi pixel lấy giá trị trung vị theo thời gian.

Xe chỉ đi qua một chỗ trong thời gian ngắn nên trung vị là mặt đường / vỉa hè không có xe.
Xe đứng yên rất lâu (đỗ bên đường) vẫn có thể còn trong ảnh nền.
"""
import cv2
import numpy as np


def sample_frames(video_path, n_frames, max_seconds=None, start_sec=1.0):
    """Đọc tuần tự (grab) và lấy n_frames frame cách đều trong [start_sec, max_seconds]."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    first = int(start_sec * fps)
    last = total - 1 if not max_seconds else min(total - 1, int(max_seconds * fps))
    if total <= 0 or last <= first:
        first, last = 0, max(total - 1, 0)
    targets = set(np.linspace(first, last, num=max(1, n_frames)).round().astype(int).tolist())
    frames, indices = [], []
    index = -1
    while index < last:
        if not cap.grab():
            break
        index += 1
        if index in targets:
            ok, frame = cap.retrieve()
            if ok:
                frames.append(frame)
                indices.append(index)
    cap.release()
    return frames, indices, fps


def median_background(frames, max_frames=60):
    """Trung vị theo từng pixel của tối đa max_frames frame."""
    if not frames:
        raise ValueError("Không có frame để tính ảnh nền")
    if len(frames) > max_frames:
        pick = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
        frames = [frames[i] for i in pick]
    stack = np.stack(frames, axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def masked_median_background(frames, masks, fallback=None, chunk_rows=64):
    """Trung vị theo pixel BỎ QUA điểm ảnh nằm trong box xe (masks: True = có xe).

    Xe đứng chờ đèn đỏ đè lên vạch dừng gần nửa thời gian nên trung vị thường không xóa được;
    bỏ điểm ảnh có xe thì vạch hiện ra. Pixel bị xe che ở MỌI mẫu thì lấy từ ảnh fallback.
    Tính theo từng dải hàng để không tốn quá nhiều RAM ở video độ phân giải cao.
    """
    stack = np.stack(frames, axis=0)                 # (N, H, W, 3) uint8
    mask = np.stack(masks, axis=0)[..., None]        # (N, H, W, 1)
    n, h, w, _ = stack.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for r0 in range(0, h, chunk_rows):
        block = stack[:, r0:r0 + chunk_rows].astype(np.float32)
        block[np.broadcast_to(mask[:, r0:r0 + chunk_rows], block.shape)] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(block, axis=0)
        holes = np.isnan(med)
        if fallback is not None:
            med[holes] = fallback[r0:r0 + chunk_rows][holes]
        else:
            med[holes] = 0
        out[r0:r0 + chunk_rows] = np.clip(med, 0, 255).astype(np.uint8)
    return out
