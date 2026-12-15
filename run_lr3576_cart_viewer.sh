#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cameras=/dev/v4l/by-id

exec python3 "$script_dir/cart_camera_viewer.py" \
    --calibration "$script_dir/lr3576_stereo_rectification.yml" \
    --stereo "$cameras/usb-XCG-251118_A_HS_CAMERA1080_01.00.00-video-index0" \
    --floor "$cameras/usb-STsmart_HD_4MP_WEBCAM_USB-video-index0" \
    --rear "$cameras/usb-XCG-260923-Z_2093-video-index0" \
    "$@"
