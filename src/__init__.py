"""Mã nguồn project traffic_monitor.

Giới hạn số luồng của OpenBLAS (thư viện tính toán của numpy) TRƯỚC KHI numpy được nạp.
Trên Jetson, OpenBLAS nhiều luồng tranh CPU với PyTorch/OpenCV làm phép tính ma trận nhỏ
(ví dụ bước ghép cặp của DeepSORT) chậm đi hàng trăm lần. Đặt biến môi trường trước khi
chạy nếu muốn giá trị khác, ví dụ: OPENBLAS_NUM_THREADS=4 ./run.sh web
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
