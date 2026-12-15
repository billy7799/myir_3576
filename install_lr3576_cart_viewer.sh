#!/usr/bin/env bash
set -euo pipefail

die() { printf 'Error: %s\n' "$*" >&2; exit 1; }

headers_deb=
desktop=true
while (( $# )); do
    case "$1" in
        --headers-deb)
            [[ $# -ge 2 && -f "$2" ]] || die "Supply a local kernel header .deb after --headers-deb."
            headers_deb="$(realpath -- "$2")"
            shift
            ;;
        --no-desktop) desktop=false ;;
        -h|--help)
            cat <<'USAGE'
Usage: ./install_lr3576_cart_viewer.sh [--headers-deb FILE] [--no-desktop]
Install the DX-M1M driver, DX-RT and YOLO26n viewer on MYIR LR3576 Ubuntu 22.04 (arm64).
Run as your desktop user. The installer uses sudo for system packages and modules.
USAGE
            exit 0
            ;;
        *) die "Unknown option: $1" ;;
    esac
    shift
done

[[ $EUID -ne 0 ]] || die "Run as your regular desktop user, without sudo."
[[ "$(dpkg --print-architecture)" == arm64 && "$(uname -m)" == aarch64 ]] || die "This installer requires arm64."
. /etc/os-release
[[ "${ID:-}:${VERSION_ID:-}" == ubuntu:22.04 ]] || die "This installer targets Ubuntu 22.04."
[[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]] || die "Deactivate the Python environment before installing."
command -v sudo >/dev/null || die "sudo is required."

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
dest="$HOME/nfs/lr3576_cart_viewer"
kernel="$(uname -r)"
build="/lib/modules/$kernel/build"
driver_bundle="$script_dir/vendor/deepx/lr3576-6.1.75-modules.tar.gz"
default_headers="$HOME/nfs/linux-headers-6.1.75-lr3576_6.1.75-1myir1_arm64.deb"
model_sha=5b2fc1f909c0c56419535d378a1e69e9ed2fba5a5e6fbc64819282409377add6
runtime_url=https://raw.githubusercontent.com/DEEPX-AI/dx_rt/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/release/3.5.1/libdxrt-bin_3.5.1_arm64.deb
driver_url=https://raw.githubusercontent.com/DEEPX-AI/dx_rt_npu_linux_driver/815a0383a823e92592a2c0e5016d954ac59f5627/release/2.7.1/dxrt-driver-dkms_2.7.1-2_all.deb
model_url=https://raw.githubusercontent.com/DEEPX-AI/dx-all-suite/0ae998eba2a9ba79603b5171b0d1ed1e4babd4fe/dx-agent-dev-showcase/ultralytics-retrain-eval-deepx-export-ppe/yolo26n_deepx_model/yolo26n.dxnn

work="$(mktemp -d /tmp/lr3576-install.XXXXXXXX)"
trap 'rm -rf -- "$work"' EXIT
chmod 755 "$work"

matches_sha() {
    local actual
    [[ -r "$2" ]] || return 1
    actual="$(sha256sum < "$2")" || return 1
    [[ "${actual%% *}" == "$1" ]]
}

download() {
    local url="$1" hash="$2" target="$3"
    curl --fail --show-error --silent --location --proto '=https' --proto-redir '=https' \
        --retry 3 --connect-timeout 15 --max-time 300 --output "$target" "$url"
    matches_sha "$hash" "$target" || die "SHA-256 mismatch for ${target##*/}."
}

apt_updated=false
apt_install() {
    if [[ "$apt_updated" == false ]]; then
        sudo apt-get update
        apt_updated=true
    fi
    sudo apt-get install --no-install-recommends -y "$@"
}

headers_ready() {
    [[ -f "$build/Makefile" && -f "$build/include/generated/autoconf.h" &&
       -f "$build/include/config/auto.conf" && -s "$build/Module.symvers" ]]
}

driver=installed
if ! modinfo -k "$kernel" dx_dma >/dev/null 2>&1 ||
   ! modinfo -k "$kernel" dxrt_driver >/dev/null 2>&1; then
    if [[ "$kernel" == 6.1.75 && "$(uname -v)" == '#1 SMP Fri Jun 27 22:50:59 CST 2025' &&
          -r /proc/config.gz && -f "$driver_bundle" ]] &&
       [[ "$(gzip -dc /proc/config.gz | sha256sum)" == '9c4897450075fc18d94725c17216fa2aa3b69221b8306086a8435b3dc755da82  -' ]]; then
        driver=bundled
    else
        driver=dkms
        if ! headers_ready && [[ -z "$headers_deb" && "$kernel" == 6.1.75 && -f "$default_headers" ]]; then
            matches_sha 50116a14ec96882900213f250c89a45681a471255b8d308dc5e59fda2a8dfd1d "$default_headers" ||
                die "The default MYIR headers have a different hash. Supply the verified matching package with --headers-deb."
            headers_deb="$default_headers"
        fi
        if ! headers_ready && [[ -z "$headers_deb" ]]; then
            die "Kernel $kernel does not match the bundled driver. Use the MYIR headers for this exact kernel with --headers-deb FILE."
        fi
    fi
fi

deps=()
[[ -r /etc/ssl/certs/ca-certificates.crt ]] || deps+=(ca-certificates)
command -v curl >/dev/null || deps+=(curl)
command -v lspci >/dev/null || deps+=(pciutils)
command -v v4l2-ctl >/dev/null || deps+=(v4l-utils)
if ! python3 -m pip --version >/dev/null 2>&1; then deps+=(python3-pip); fi
if ! python3 -c 'import numpy' >/dev/null 2>&1; then deps+=(python3-numpy); fi
if ! python3 -c 'import cv2, re; assert re.search(r"^\s*GUI:\s*(?!NONE\b)\w+", cv2.getBuildInformation(), re.M)' >/dev/null 2>&1; then
    deps+=(python3-opencv)
fi
if (( ${#deps[@]} )); then apt_install "${deps[@]}"; fi
[[ -n "$(lspci -Dn -d 1ff4:)" ]] || die "DEEPX PCIe device (vendor 1ff4) is missing. Check the DX-M1M connection."

model="$dest/models/yolo26n.dxnn"
if ! matches_sha "$model_sha" "$model"; then
    model="$work/yolo26n.dxnn"
    download "$model_url" "$model_sha" "$model"
fi

case "$driver" in
    bundled)
        matches_sha ccab3aca33df1b67c0b2633962d05710d0c14a89ea73ed47a54a1e37a85b2bee "$driver_bundle" ||
            die "Bundled module archive failed its checksum."
        tar -xzf "$driver_bundle" -C "$work" -- dx_dma.ko dxrt_driver.ko
        for module in dx_dma dxrt_driver; do
            read -r vermagic < <(modinfo -F vermagic "$work/$module.ko")
            [[ "$vermagic" == "$kernel SMP mod_unload aarch64" ]] ||
                die "Unexpected vermagic on $module."
        done
        sudo install -d -m 755 "/lib/modules/$kernel/extra/deepx"
        sudo install -m 644 "$work/dx_dma.ko" "$work/dxrt_driver.ko" "/lib/modules/$kernel/extra/deepx/"
        sudo depmod -a "$kernel"
        ;;
    dkms)
        if ! headers_ready; then
            install -m 644 "$headers_deb" "$work/myir-kernel-headers.deb"
            apt_install "$work/myir-kernel-headers.deb"
        fi
        headers_ready || die "Incomplete kernel build files at $build."
        download "$driver_url" 058b2e61a6a3e8b710af4bd2054dcbdf431c8ea8bd57c5c9ce1b1d61e963e844 "$work/${driver_url##*/}"
        apt_install "$work/${driver_url##*/}"
        ;;
    installed) printf 'Using the existing DEEPX driver for %s.\n' "$kernel" ;;
esac
if [[ ! -c /dev/dxrt0 ]]; then
    sudo modprobe dx_dma
    sudo modprobe dxrt_driver
    command -v udevadm >/dev/null && sudo udevadm settle --timeout=10 || true
fi
[[ -c /dev/dxrt0 && -r /dev/dxrt0 && -w /dev/dxrt0 ]] ||
    die "The current user cannot access /dev/dxrt0. Check the DEEPX driver and device permissions."
if [[ "$driver" != installed || "$(modinfo -k "$kernel" -F filename dxrt_driver)" == "/lib/modules/$kernel/extra/deepx/dxrt_driver.ko" ]] &&
   [[ ! -f /etc/modules-load.d/deepx-lr3576.conf ]]; then
    printf 'dx_dma\ndxrt_driver\n' > "$work/deepx-lr3576.conf"
    sudo install -m 644 "$work/deepx-lr3576.conf" /etc/modules-load.d/deepx-lr3576.conf
fi

if ! command -v dxcli >/dev/null && [[ ! -x /usr/local/bin/dxcli ]]; then
    download "$runtime_url" 9ba6c9af7da6d06391172401eb6a8d0ec5204e4c76d16a45a09e27ba570a3644 "$work/${runtime_url##*/}"
    apt_install "$work/${runtime_url##*/}"
fi
dxcli="$(command -v dxcli || printf '%s' /usr/local/bin/dxcli)"
status="$("$dxcli" --status)"
printf '%s\n' "$status"
[[ "$status" =~ Device[[:space:]]+[0-9]+:[[:space:]]+M1M([,[:space:]]|$) ]] ||
    die "DX-RT did not report a DX-M1M device."

if ! python3 -c 'from dx_engine import InferenceEngine, InferenceOption' >/dev/null 2>&1; then
    py_tag="$(python3 -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
    shopt -s nullglob
    wheels=(/usr/share/libdxrt-bin/python/dx_engine-*-"$py_tag"-"$py_tag"-*.whl)
    shopt -u nullglob
    [[ ${#wheels[@]} -eq 1 ]] || die "No unique DX-RT wheel for Python $py_tag was found in the installed runtime."
    python3 -m pip install --user --no-deps --no-index "${wheels[0]}"
fi

printf 'Checking YOLO26n inference on DX-M1M...\n'
(
    cd -- "$script_dir"
    timeout 90s python3 - "$model" <<'PY'
from pathlib import Path
import sys

import numpy as np
from dx_stereo_detection import Yolo26

model = Yolo26(Path(sys.argv[1]), confidence=0.4)
frame = np.full((640, 640, 3), 114, dtype=np.uint8)
for _ in range(3):
    model.predict(frame)
print("DX-M1M: YOLO26n inference and six output tensors verified (3 runs).")
PY
)

install -d "$dest/models"
if [[ "$script_dir" != "$(cd -- "$dest" && pwd -P)" ]]; then
    for name in cart_camera_viewer.py dx_stereo_detection.py floor_step.py xcg11860_rectification.yml README.md README_KO.md; do
        install -m 644 "$script_dir/$name" "$dest/$name"
    done
    for name in run_lr3576_cart_viewer.sh install_lr3576_cart_viewer_launcher.sh; do
        install -m 755 "$script_dir/$name" "$dest/$name"
    done
    if [[ ! -e "$dest/lr3576_stereo_rectification.yml" && ! -L "$dest/lr3576_stereo_rectification.yml" ]]; then
        install -m 644 "$script_dir/lr3576_stereo_rectification.yml" "$dest/"
    fi
fi
if [[ "$model" != "$dest/models/yolo26n.dxnn" ]]; then
    staged_model="$(mktemp -- "$dest/models/.yolo26n.XXXXXXXX")"
    install -m 644 "$model" "$staged_model"
    mv -fT -- "$staged_model" "$dest/models/yolo26n.dxnn"
fi
if [[ "$desktop" == true ]]; then
    "$dest/install_lr3576_cart_viewer_launcher.sh"
fi
printf 'Installed. Start the viewer with:\n  %q\n' "$dest/run_lr3576_cart_viewer.sh"
