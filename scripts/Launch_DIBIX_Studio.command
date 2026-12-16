#!/bin/zsh
# DIBIX Studio Chairside macOS Finder launcher (UTF-8, isolated Python env, no PHI echo).
export PYTHONUTF8=1 LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8
unset PYTHONHOME PYTHONPATH PYTHONNOUSERSITE VIRTUAL_ENV PYTHONOPTIMIZE PYTHONSTARTUP
export IMPLANTVN_ROOT="${0:A:h:h}" IMPLANTVN_NO_AUTOLOAD=1
for exe in "${IMPLANTVN_SLICER_EXE:-}" "${SLICER_EXE:-}" \
           "/Applications/Slicer.app/Contents/MacOS/Slicer" \
           "$HOME/Applications/Slicer.app/Contents/MacOS/Slicer"; do
    [[ -f "$exe" && -x "$exe" ]] || continue
    "$exe" --no-splash --no-main-window \
        --additional-module-paths "$IMPLANTVN_ROOT/slicer/ImplantVN" \
        --python-script "$IMPLANTVN_ROOT/scripts/launch_implantvn_chairside.py" -- "$@" >/dev/null 2>/dev/null
    code=$?
    if (( code )); then
        print -u2 "[DIBIX Studio] Chairside launch failed (exit code $code). Run scripts/clinic_preflight.py or scripts/windows_smoke_bundle.py."
    fi
    exit "$code"
done
print -u2 "[DIBIX Studio] Install 3D Slicer 5.8+ in Applications or set IMPLANTVN_SLICER_EXE to the Slicer executable."
exit 1
