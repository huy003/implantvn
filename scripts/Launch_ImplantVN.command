#!/bin/zsh
# Finder launch, including installations without a system Python.
export PYTHONUTF8=1 LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
export IMPLANTVN_ROOT="${0:A:h:h}" IMPLANTVN_NO_AUTOLOAD=1
for exe in "${IMPLANTVN_SLICER_EXE:-}" "${SLICER_EXE:-}" \
           "/Applications/Slicer.app/Contents/MacOS/Slicer" \
           "$HOME/Applications/Slicer.app/Contents/MacOS/Slicer"; do
    [[ -f "$exe" && -x "$exe" ]] || continue
    "$exe" --no-splash --no-main-window \
        --additional-module-paths "$IMPLANTVN_ROOT/slicer/ImplantVN" \
        --python-script "$IMPLANTVN_ROOT/scripts/launch_implantvn_chairside.py" -- "$@" >/dev/null 2>&1
    code=$?
    if (( code )); then
        print -u2 "Chairside launch failed. Run clinic_preflight.py."
    fi
    exit "$code"
done
print -u2 "Install Slicer 5.8+ in Applications or set IMPLANTVN_SLICER_EXE to the Slicer executable."
exit 1
