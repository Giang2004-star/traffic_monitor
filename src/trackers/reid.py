"""Trích đặc trưng ReID cho DeepSORT: MobileNetV2 (trọng số đi kèm gói deep-sort-realtime).

Khác bản mặc định của deep-sort-realtime (tiền xử lý từng crop, chạy lô 16 ảnh):
  - Cắt + resize mọi crop của frame bằng OpenCV, chuẩn hóa cả khối bằng numpy.
  - Ghép thành MỘT tensor, đưa lên GPU, chạy MỘT lần forward FP16 cho cả frame.
Tiền xử lý giữ đúng như gói gốc: BGR -> RGB, resize 224x224, chia 255, chuẩn hóa mean/std ImageNet.

Kích thước lô được đệm lên các mức cố định BATCH_BUCKETS (8, 16, 32, 64, 128) và mọi mức được
chạy thử lúc khởi tạo. Nhờ vậy số xe thay đổi giữa các frame không làm GPU gặp kích thước lô mới
(lần đầu gặp một kích thước mới có thể rất chậm do chọn thuật toán / dịch kernel trên Jetson).
"""
import threading
import time

import cv2
import numpy as np

INPUT_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

BATCH_BUCKETS = (8, 16, 32, 64, 128)

_EMBEDDER = None
_EMBEDDER_LOCK = threading.Lock()


def get_shared_embedder(half=True):
    """Nạp mô hình ReID một lần cho cả chương trình (tránh tốn bộ nhớ GPU khi bấm Bắt đầu nhiều lần)."""
    global _EMBEDDER
    with _EMBEDDER_LOCK:
        if _EMBEDDER is None:
            _EMBEDDER = BatchReIDEmbedder(half=half)
        return _EMBEDDER


class BatchReIDEmbedder(object):
    def __init__(self, half=True):
        import torch
        from deep_sort_realtime.embedder.embedder_pytorch import MobileNetv2_Embedder
        self.torch = torch
        self.gpu = torch.cuda.is_available()
        # Dùng lại lớp của gói để nạp đúng kiến trúc + trọng số, sau đó tự chạy forward theo lô
        base = MobileNetv2_Embedder(half=half, max_batch_size=16, bgr=True, gpu=self.gpu)
        self.model = base.model
        self.half = bool(base.half)
        self.device = "cuda" if self.gpu else "cpu"
        self.last_time_ms = 0.0
        self.last_prep_ms = 0.0   # cắt + resize + chuẩn hóa (CPU)
        self.last_gpu_ms = 0.0    # đưa lên GPU + forward + lấy về (có đồng bộ GPU)
        self.last_batch = 0
        self.last_padded = 0
        self.warmup()

    def warmup(self):
        """Chạy thử mọi mức kích thước lô (mỗi mức 2 lần). Chỉ cần khi chạy GPU."""
        if not self.gpu:
            return
        dummy = np.zeros((BATCH_BUCKETS[-1], 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
        for size in BATCH_BUCKETS:
            for _ in range(2):
                self._forward(dummy[:size])

    def _forward(self, batch_nchw):
        torch = self.torch
        with torch.no_grad():
            tensor = torch.from_numpy(batch_nchw).to(self.device)
            if self.half:
                tensor = tensor.half()
            feats = self.model(tensor).float().cpu().numpy()  # .cpu() buộc chờ GPU chạy xong
        return feats

    def crop_boxes(self, frame, boxes_xyxy):
        """Cắt vùng xe trong frame, resize về 224x224. Trả về mảng (N, 224, 224, 3) BGR uint8."""
        h, w = frame.shape[:2]
        crops = np.zeros((len(boxes_xyxy), INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
            x1, y1 = max(int(x1), 0), max(int(y1), 0)
            x2, y2 = min(int(round(x2)), w), min(int(round(y2)), h)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue  # box quá nhỏ: để ảnh đen
            crops[i] = cv2.resize(frame[y1:y2, x1:x2], (INPUT_SIZE, INPUT_SIZE))
        return crops

    def embed(self, frame, boxes_xyxy):
        """Đặc trưng (N, 1280) cho N box, một lần forward (đệm lô lên mức cố định)."""
        t0 = time.time()
        n = len(boxes_xyxy)
        if n == 0:
            self.last_time_ms = self.last_prep_ms = self.last_gpu_ms = 0.0
            self.last_batch = self.last_padded = 0
            return np.zeros((0, 1280), dtype=np.float32)
        crops = self.crop_boxes(frame, boxes_xyxy)
        batch = crops[..., ::-1].astype(np.float32) / 255.0      # BGR -> RGB, 0..1
        batch = (batch - MEAN) / STD                              # chuẩn hóa ImageNet
        batch = batch.transpose(0, 3, 1, 2)                       # NHWC -> NCHW
        t1 = time.time()
        feats = []
        start = 0
        while start < n:
            chunk = batch[start:start + BATCH_BUCKETS[-1]]
            if self.gpu:  # GPU: đệm lên mức cố định; CPU: không đệm (đệm chỉ làm chậm thêm)
                size = next(b for b in BATCH_BUCKETS if b >= len(chunk))
                padded = np.zeros((size, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
                padded[:len(chunk)] = chunk
            else:
                size, padded = len(chunk), np.ascontiguousarray(chunk)
            feats.append(self._forward(padded)[:len(chunk)])
            start += len(chunk)
            self.last_padded = size
        t2 = time.time()
        self.last_prep_ms = (t1 - t0) * 1000.0
        self.last_gpu_ms = (t2 - t1) * 1000.0
        self.last_time_ms = (t2 - t0) * 1000.0
        self.last_batch = n
        return np.concatenate(feats, axis=0)
