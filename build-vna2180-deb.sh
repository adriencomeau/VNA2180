#!/usr/bin/env bash
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

# Build a native Debian/Mint package from the existing VNA2180 V1.2 source.
set -euo pipefail
src=$(realpath "${1:-.}")

version=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$src/vna2180/__init__.py")

if [[ -z "$version" ]]; then
    echo "ERROR: Unable to determine application version" >&2
    exit 1
fi

out="$PWD/vna2180_${version}_all.deb"
[[ -f "$src/vna_app.py" ]] || { echo "Missing $src/vna_app.py" >&2; exit 1; }
[[ -f "$src/ham_bands.json" ]] || { echo "Missing $src/ham_bands.json" >&2; exit 1; }
for mod in __init__ hardware rawio measurement processing calibration analysis printer plotter; do
  [[ -f "$src/vna2180/$mod.py" ]] || { echo "Missing $src/vna2180/$mod.py" >&2; exit 1; }
done
[[ -f "$src/icons/vna2180.png" ]] || { echo "Missing $src/icons/vna2180.png" >&2; exit 1; }
# Read the actual PNG dimensions without external image libraries.
icon_size=$(python3 - "$src/icons/vna2180.png" <<'PYICON'
import struct, sys
with open(sys.argv[1], 'rb') as f:
    header = f.read(24)
if len(header) != 24 or header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
    sys.exit('Invalid PNG icon')
w, h = struct.unpack('>II', header[16:24])
if w != h or w not in (16, 22, 24, 32, 36, 48, 64, 72, 96, 128, 192, 256, 512):
    sys.exit(f'Use a standard square icon size, preferably 256x256; found {w}x{h}')
print(f'{w}x{h}')
PYICON
)
command -v dpkg-deb >/dev/null
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
root="$work/pkg"
app="$root/usr/lib/vna2180"
icon_dir="$root/usr/share/icons/hicolor/$icon_size/apps"
mkdir -p "$root/DEBIAN" "$app/vna2180" "$app/icons" "$root/usr/bin" "$root/usr/share/applications" "$icon_dir"
# Install source files, not user measurements or calibration files.
install -m 644 "$src/vna_app.py" "$app/"
if [[ -f "$src/main.py" ]]; then
  install -m 644 "$src/main.py" "$app/"
fi
install -m 644 "$src/vna2180/"*.py "$app/vna2180/"
install -m 644 "$src/ham_bands.json" "$app/"
# Use exactly the existing project icon for the menu and application assets.
install -m 644 "$src/icons/vna2180.png" "$icon_dir/vna2180.png"
install -m 644 "$src/icons/vna2180.png" "$app/icons/vna2180.png"
cat > "$root/DEBIAN/control" <<CONTROL
Package: vna2180
Version: $version
Section: electronics
Priority: optional
Architecture: all
Maintainer: VNA2180 local package builder <local@localhost>
Depends: python3, python3-tk, python3-numpy, python3-pandas, python3-matplotlib, python3-serial, python3-scipy, python3-scikit-rf
Description: VNA2180 vector network analyzer desktop application
 Linux desktop interface for the VNA2180 measurement and calibration tools.
CONTROL
cat > "$root/usr/bin/vna2180" <<'LAUNCH'
#!/bin/sh
set -eu
# Use a writable data directory; override for an existing project data directory.
data=${VNA2180_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/vna2180}
mkdir -p "$data/raw" "$data/plots"
cd "$data"
export PYTHONPATH="/usr/lib/vna2180${PYTHONPATH:+:$PYTHONPATH}"
exec /usr/bin/python3 /usr/lib/vna2180/vna_app.py "$@"
LAUNCH
chmod 755 "$root/usr/bin/vna2180"
cat > "$root/usr/share/applications/vna2180.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=VNA2180
Comment=Vector network analyzer
Exec=/usr/bin/vna2180
Icon=/usr/share/icons/hicolor/256x256/apps/vna2180.png
Terminal=false
Categories=Science;Electronics;
StartupNotify=true
DESKTOP
# Install copyright and license information.
doc_dir="$root/usr/share/doc/vna2180"
mkdir -p "$doc_dir"

cat > "$doc_dir/copyright" <<'COPYRIGHT'
VNA2180

Copyright (C) 2025-2026 Adrien Comeau

License: GPL-3.0-or-later

This software is distributed without any warranty.

The complete GNU General Public License version 3 is available at:
 /usr/share/common-licenses/GPL-3
COPYRIGHT

# Root ownership inside the package does not require sudo to build.
dpkg-deb --root-owner-group --build "$root" "$out"
printf '\nInstall with:\n  sudo apt install "%s"\n' "$out"
printf 'Data directory: ~/.local/share/vna2180 (unless XDG_DATA_HOME or VNA2180_DATA_DIR overrides it).\n'
printf 'Copy existing raw calibration data into the corresponding relative paths in this directory.\n'
