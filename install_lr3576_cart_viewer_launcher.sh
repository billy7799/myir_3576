#!/usr/bin/env bash
set -euo pipefail

viewer="$HOME/nfs/lr3576_cart_viewer/run_lr3576_cart_viewer.sh"
if [[ ! -x "$viewer" ]]; then
    printf 'Viewer launcher is missing or not executable: %s\n' "$viewer" >&2
    exit 1
fi

desktop_dir=
if command -v xdg-user-dir >/dev/null 2>&1; then
    desktop_dir="$(xdg-user-dir DESKTOP)"
fi
if [[ -z "$desktop_dir" || "$desktop_dir" == "$HOME" ]]; then
    desktop_dir="$HOME/Desktop"
fi
mkdir -p -- "$desktop_dir"

launcher="$desktop_dir/LR3576_Cart_Camera_Viewer.desktop"
temp_dir="$(mktemp -d -- "$desktop_dir/.lr3576-launcher.XXXXXX")"
temp_launcher="$temp_dir/${launcher##*/}"
trap 'rm -f -- "$temp_launcher"; rmdir -- "$temp_dir"' EXIT

python3 - "$viewer" > "$temp_launcher" <<'PY'
import sys

path = sys.argv[1]
quoted = '"' + ''.join(
    '%%' if c == '%' else '\\' + c if c in '\\"$`' else c
    for c in path
) + '"'
exec_value = quoted.replace('\\', '\\\\')
print(
    '[Desktop Entry]\n'
    'Type=Application\n'
    'Name=LR3576 Cart Camera Viewer\n'
    'Name[ko]=LR3576 카트 카메라 뷰어\n'
    f'Exec={exec_value}\n'
    'Icon=camera-video\n'
    'Terminal=false\n'
)
PY
if command -v desktop-file-validate >/dev/null 2>&1; then
    desktop-file-validate "$temp_launcher"
fi
chmod 755 "$temp_launcher"
mv -f -- "$temp_launcher" "$launcher"

if command -v gio >/dev/null 2>&1; then
    session_bus="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/bus"
    if [[ -z "${DBUS_SESSION_BUS_ADDRESS:-}" && -S "$session_bus" ]]; then
        export DBUS_SESSION_BUS_ADDRESS="unix:path=$session_bus"
    fi
    checksum="$(sha256sum -- "$launcher" | cut -d ' ' -f 1)"
    if ! gio set -t string "$launcher" metadata::xfce-exe-checksum "$checksum"; then
        printf 'Launcher installed. Approve it on the desktop if Xfce prompts.\n' >&2
    fi
fi

printf 'Installed %s\n' "$launcher"
