#!/usr/bin/env bash
# Chuyển mọi video HEVC trong data/videos sang H.264 (gọi lại ./run.sh convert --all).
# Ví dụ giảm 60 fps xuống 30 fps: scripts/convert_hevc.sh --fps 30
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
exec ./run.sh convert --all "$@"
