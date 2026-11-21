#!/usr/bin/env bash
# Cài các gói còn thiếu vào venv ~/envs/traffic. KHÔNG cần sudo.
# - Chỉ cài gói nào import lỗi; gói đã có thì bỏ qua.
# - Gói có thể kéo theo opencv-python hoặc torch CPU thì cài --no-deps.
# - Cuối cùng kiểm tra lại torch (CUDA), cv2 (GStreamer), numpy 1.23.5.
set -u
cd "$(dirname "$(readlink -f "$0")")"
VENV="${VENV:-$HOME/envs/traffic}"

if [ ! -f "$VENV/bin/activate" ]; then
  echo "[FAIL] Không thấy venv $VENV"; exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
export PIP_CONSTRAINT="$PWD/constraints.txt"   # không cho pip đụng tới numpy
echo "venv: $VIRTUAL_ENV  |  python: $(python --version 2>&1)"

FAILED=0
# need_pkg <module_python> <pip_spec> <deps|nodeps>
need_pkg() {
  local module="$1" spec="$2" mode="$3"
  if python -c "import $module" >/dev/null 2>&1; then
    echo "[OK]   $module đã có"
    return
  fi
  echo "[CÀI]  $spec ($mode)"
  if [ "$mode" = "nodeps" ]; then
    pip install --no-deps "$spec" || FAILED=1
  else
    pip install "$spec" || FAILED=1
  fi
}

echo "== Gói cần thiết"
need_pkg yaml  "PyYAML>=5.3"      deps
need_pkg flask "flask>=1.1,<2.1"  deps
need_pkg scipy "scipy>=1.5,<1.11" deps     # ByteTrack (Hungarian); numpy đã ghim bằng constraints.txt
need_pkg deep_sort_realtime "deep-sort-realtime==1.3.2" nodeps   # DeepSORT; --no-deps để không kéo opencv-python

echo "== Tạo thư mục dữ liệu"
mkdir -p data/videos data/videos_original data/ground_truth outputs/logs outputs/snapshots
chmod +x run.sh install.sh scripts/*.sh 2>/dev/null || true

echo "== Kiểm tra lại các gói quan trọng"
python - << 'PY'
import sys
ok = True
try:
    import torch
    cuda = torch.cuda.is_available()
    print("torch", torch.__version__, "| CUDA:", cuda)
    ok &= cuda
except Exception as e:
    print("torch LỖI:", e); ok = False
try:
    import cv2
    gst = any("GStreamer" in l and "YES" in l for l in cv2.getBuildInformation().splitlines())
    print("cv2", cv2.__version__, "| GStreamer:", gst, "|", cv2.__file__)
    ok &= gst
except Exception as e:
    print("cv2 LỖI:", e); ok = False
try:
    import numpy
    print("numpy", numpy.__version__)
    ok &= numpy.__version__ == "1.23.5"
except Exception as e:
    print("numpy LỖI:", e); ok = False
print("=> KẾT QUẢ:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
CHECK=$?
if [ $FAILED -ne 0 ] || [ $CHECK -ne 0 ]; then
  echo "[FAIL] install.sh có lỗi, gửi lại toàn bộ output"; exit 1
fi
echo "[PASS] install.sh xong. Chạy tiếp: ./run.sh check"
