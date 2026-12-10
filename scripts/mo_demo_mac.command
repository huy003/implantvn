#!/bin/bash
# Mở demo ImplantVN (phantom R46/R16) trong 3D Slicer trên macOS. Bấm đúp file này trong Finder.
# PHANTOM TỔNG HỢP — KHÔNG DÙNG LÂM SÀNG.
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SLICER="$HOME/Applications/Slicer.app/Contents/MacOS/Slicer"
[ -x "$SLICER" ] || SLICER="/Applications/Slicer.app/Contents/MacOS/Slicer"
if [ ! -x "$SLICER" ]; then echo "Không tìm thấy 3D Slicer (~/Applications hoặc /Applications)."; read -r; exit 1; fi
if [ ! -f "$REPO/outputs/demo_bundles/r46/manifest.json" ] || [ ! -f "$REPO/outputs/demo_bundles/r16/manifest.json" ]; then
  echo "Đang dựng dữ liệu demo (1-2 phút)..."
  "$REPO/.venv/bin/python" "$REPO/scripts/build_demo_bundles.py" || { echo "Dựng dữ liệu demo lỗi."; read -r; exit 1; }
fi
exec "$SLICER" --additional-module-paths "$REPO/slicer/ImplantVN" --python-code "slicer.util.selectModule('ImplantVN')"
