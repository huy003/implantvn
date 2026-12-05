"""Cross-version DICOM writer compatible with pydicom 2.4.x and pydicom >= 3.0."""
from __future__ import annotations

import inspect
import os
from pathlib import Path

import pydicom
from pydicom.dataset import Dataset


def _dcmwrite_format_kwargs() -> dict[str, bool]:
    """Select the Part-10 file format flag supported by the installed pydicom."""
    params = inspect.signature(pydicom.dcmwrite).parameters
    if "enforce_file_format" in params:
        return {"enforce_file_format": True}
    if "write_like_original" in params:
        return {"write_like_original": False}
    return {}


def write_dicom(path: str | os.PathLike[str], ds: Dataset) -> None:
    """Write *ds* as a standard Part-10 DICOM file to *path*."""
    target = Path(path)
    pydicom.dcmwrite(target, ds, **_dcmwrite_format_kwargs())
