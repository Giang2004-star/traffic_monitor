#!/usr/bin/env bash
# Lệnh chạy chính của traffic_monitor.
#   ./run.sh <lệnh> [tham số]     (xem ./run.sh help)
# Biến môi trường: CONFIG (mặc định config/default.yaml), VENV (mặc định ~/envs/traffic)
cd "$(dirname "$(readlink -f "$0")")"
VENV="${VENV:-$HOME/envs/traffic}"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"   # script activate cũng nạp LD_LIBRARY_PATH cho OpenBLAS
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
# OpenBLAS 1 luồng: tránh tranh CPU với PyTorch/OpenCV (DeepSORT chậm hàng trăm lần nếu để mặc định).
# Muốn thử giá trị khác: OPENBLAS_NUM_THREADS=4 ./run.sh bench-track video_moi.mp4
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
CONFIG="${CONFIG:-config/default.yaml}"

usage() {
  cat << 'TXT'
Cách dùng: ./run.sh <lệnh> [tham số]

Các lệnh:
  web                       chạy web (http://<ip_jetson>:8080)
  check [--quick|--models]  kiểm tra môi trường (--models: nạp thử 2 detector)
  probe <video|camera>      đọc thử nguồn video, đo fps, lưu ảnh vào outputs/snapshots
  convert <video>|--all     chuyển HEVC -> H.264 (tùy chọn --fps 30, --method gst|ffmpeg, --force)
  selftest                  tự kiểm tra code bằng video giả (không cần GPU)
  gt-extract [--frames N] [--videos a.mp4] [--skip-prelabel]
                            cắt frame + gán nhãn sơ bộ yolo11s + zip phẳng cho Roboflow
  bench <video> [--frames 300]
                            đo tốc độ YOLO11n và YOLOv8n trên cùng các frame, lưu CSV
  bench-track <video> [--frames 300] [--detector yolov8n] [--profile]
                            đo ByteTrack và DeepSORT trên cùng detection: ms, số ID, track ngắn

  process <video> [--detector yolov8n] [--tracker deepsort] [--save-video]
                            chạy trọn video không cần web, lưu vi phạm + CSV, in tổng kết
  calibrate <video> [--no-track] [--track-seconds 60] [--keep-stop-line]
                            hiệu chỉnh cảnh tự động bằng phát hiện biên (sửa tiếp trên web)
  bench-bg <video> [--detector yolo11n|none] [--gt data/ground_truth/gt [--drop 0.3]]
                            so sánh ảnh nền v1.0 (trung vị) và v1.1 (frame sạch) -> outputs/bg_compare/
  bench-bg --synthetic      như trên trên video giả có ảnh nền thật (đo MAE)

  gt-import <file.zip>      nhập file export Roboflow (YOLOv8/YOLOv11), ánh xạ lớp theo tên
  eval [--min-box-size 8]   đánh giá YOLO11n và YOLOv8n với ground truth, xuất CSV + biểu đồ
  compare <video> [--max-frames 1800]
                            so sánh 2 detector x 2 tracker trên cùng video (FPS, số ID, track ngắn)
  report [--videos a.mp4] [--skip-compare] [--max-frames N]
                            chạy process + compare cho mọi video, đọc eval mới nhất -> outputs/report/*.md
TXT
}

cmd="${1:-help}"
[ $# -gt 0 ] && shift
case "$cmd" in
  web)       exec python -m src.web.app --config "$CONFIG" "$@" ;;
  check)     exec python check_env.py --config "$CONFIG" "$@" ;;
  probe)     exec python -m src.common.video_source --config "$CONFIG" "$@" ;;
  convert)   exec python -m src.common.convert_video --config "$CONFIG" "$@" ;;
  selftest)  exec python tests/selftest.py "$@" ;;
  process)   exec python -m src.pipeline.process --config "$CONFIG" "$@" ;;
  bench)     exec python -m src.detectors.bench --config "$CONFIG" "$@" ;;
  bench-track) exec python -m src.trackers.bench --config "$CONFIG" "$@" ;;
  gt-extract) exec python -m src.ground_truth.cli --config "$CONFIG" "$@" ;;
  calibrate) exec python -m src.scene.calibrate --config "$CONFIG" "$@" ;;
  bench-bg)
    if [ "${1:-}" = "--synthetic" ]; then shift; exec python tests/bg_synthetic_bench.py "$@"; fi
    exec python -m src.scene.bench_background --config "$CONFIG" "$@" ;;
  gt-import) exec python -m src.ground_truth.import_roboflow --config "$CONFIG" "$@" ;;
  eval)      exec python -m src.evaluation.evaluate --config "$CONFIG" "$@" ;;
  compare)   exec python -m src.evaluation.compare --config "$CONFIG" "$@" ;;
  report)    exec python -m src.report.build_report --config "$CONFIG" "$@" ;;
  help|-h|--help) usage ;;
  *) echo "Lệnh không hợp lệ: $cmd"; usage; exit 1 ;;
esac
