#!/bin/bash
# Mở ImplantVN (ca mẫu thật hàm dưới tự nạp) trong 3D Slicer trên macOS. Bấm đúp file này trong Finder.
# DỮ LIỆU NỘI BỘ, NHÁP / NGHIÊN CỨU — KHÔNG DÙNG LÂM SÀNG. Không dựng/mở phantom R46/R16.
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SLICER="$HOME/Applications/Slicer.app/Contents/MacOS/Slicer"
[ -x "$SLICER" ] || SLICER="/Applications/Slicer.app/Contents/MacOS/Slicer"
if [ ! -x "$SLICER" ]; then echo "Không tìm thấy 3D Slicer (~/Applications hoặc /Applications)."; read -r; exit 1; fi

# Đã có một Slicer đang chạy ImplantVN -> chỉ đưa lên trước, không mở bản thứ hai.
if pgrep -f "Slicer.*additional-module-paths.*ImplantVN" >/dev/null 2>&1; then
  echo "ImplantVN đang chạy — đưa cửa sổ Slicer lên trước."
  osascript -e 'tell application "Slicer" to activate' >/dev/null 2>&1 \
    || osascript -e 'tell application "3D Slicer" to activate' >/dev/null 2>&1
  exit 0
fi

# Bundle ca thật (không đụng bundle nếu đã có).
BUNDLES="${IMPLANTVN_DEMO_BUNDLE_DIR:-$REPO/outputs/demo_bundles}"
if [ ! -f "$BUNDLES/real_lower/manifest.json" ] || [ ! -f "$BUNDLES/real_upper/manifest.json" ]; then
  echo "Đang dựng bundle ca mẫu thật (hàm dưới + hàm trên)..."
  "$REPO/.venv/bin/python" "$REPO/scripts/build_real_sample_bundles.py" \
    || { echo "Dựng bundle ca thật lỗi (cần IVN_EXTERNAL_SAMPLES_DIR hoặc config/external_samples.local.json)."; read -r; exit 1; }
fi
export IMPLANTVN_DEMO_BUNDLE_DIR="$BUNDLES"
exec "$SLICER" --additional-module-paths "$REPO/slicer/ImplantVN" --python-code "slicer.util.selectModule('ImplantVN')"
