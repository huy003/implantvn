# A10-07 DONE — pydicom 2.4 compatibility (`write_dicom`) & Slicer 5.8/5.10 audit
- Branch: `wp/A10-07` · Model tier: `Hydrogen / flash` · Mức kiểm chứng: `synthetic/unit + real Python 3.9/pydicom 2.4 venv on Mac; Windows Slicer pending`.
- Files: `ivn/geom/dicom_write.py` (new), `ivn/geom/phantom.py`, `ivn/geom/phantom_sinus.py`, `ivn/geom/phantom_ios.py` (`write_dicom` call/import only), `outputs/agent_mailbox/to_claude/A10-07_DONE.md`.
- `write_dicom(path, ds)` inspects `inspect.signature(pydicom.dcmwrite).parameters`: uses `enforce_file_format=True` (`pydicom>=3.0`) else `write_like_original=False` (`pydicom 2.4.x`).
- Main venv `PYTHONPATH=. ../.venv/bin/python -m pytest -q`: `1139 passed, 24 xfailed in 251.72s (0:04:11)`.
- Py3.9 (`python=3.9.6, numpy=1.26.4, pydicom=2.4.4`) `PYTHONPATH=. ../.venv/bin/python scripts/test_py39.py`: `2 failed, 1177 passed, 24 xfailed, 14 warnings in 480.16s (0:08:00)` (0 errors; all 148 A10-06 pydicom errors fixed).
- Note on 2 `test_py39.py` failures (out-of-scope `tests/geom/test_roi_crop.py:380,481`): `float32` `occ.sum()` vs full-vol `ref.sum()` differs by 1-2 ULPs (`11302.201171875` vs `11302.2001953125`/`11302.19921875`, `abs=1e-6`) on `numpy==1.26.4`; needs `dtype=np.float64` sum in `test_roi_crop.py` (untouched per WP scope).
- Portability `scripts/check_portability.py ivn/geom/dicom_write.py ivn/geom/phantom.py ivn/geom/phantom_sinus.py ivn/geom/phantom_ios.py`: `OK: 0 portability violations found.`
- Slicer 5.8 (`v5.8.0`/`v5.8.1`): `pydicom==2.4.4` (`https://github.com/Slicer/Slicer/blob/v5.8.1/SuperBuild/External_python-dicom-requirements.cmake`); `matplotlib` NOT bundled (`https://github.com/Slicer/Slicer/tree/v5.8.1/SuperBuild`).
- Slicer 5.10 (`v5.10.0`): `pydicom==2.4.4` (`https://github.com/Slicer/Slicer/blob/v5.10.0/SuperBuild/External_python-dicom-requirements.cmake`); `matplotlib` NOT bundled (`https://github.com/Slicer/Slicer/tree/v5.10.0/SuperBuild`).
TIẾP: Claude review & merge wp/A10-07.
