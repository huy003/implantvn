# A2-02 DONE — `ivn/seg_runner.py` (DentalSegmentator / nnU-Net runner + hash cache)
- Branch: `wp/A2-02` (chưa merge `main`, chưa push). Model tier: `inherit` (Neon XHigh).
- Mức kiểm chứng: `synthetic/mock-unit — real execution awaits workstation_report.json` (zero Slicer/network calls).
- Files created: `ivn/seg_runner.py`, `tests/test_seg_runner.py`, `outputs/agent_mailbox/to_claude/A2-02_DONE.md` (0 diff ngoài phạm vi; không thêm dependency).
- Nội dung: `SegRunnerConfig`, `SegmentationResult`, `SegmentationError`, `DENTAL_SEGMENTATOR_LABELS` (nhãn 5 `mandibular_canal` không lọc island; cảnh báo không phân đoạn xoang hàm), `resolve_device` (CUDA-first cho Windows, fail-closed), `compute_volume_hash` (SHA-256 độc lập OS/host/device), `build_command` (`shell=False`, Windows/macOS, darwin `-npp 0 -nps 0`), `run_segmentation` (bọc `LabelMap`, cache atomic `.npz`+`.meta.json` kiểm SHA-256 + `assert_affine_matches`, luôn `review_status="draft_ai"`, NIfTI LPS↔RAS qua `ivn.frames`).
- Portability & Py3.9: `scripts/check_portability.py ivn/seg_runner.py` -> `OK: 0 portability violations found.`; `ast.parse(..., feature_version=(3, 9))` -> `PY39_AST_OK`; NumPy 1.26+ compatible.
- Test command: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest last line: `629 passed, 55 xfailed, 7 warnings in 7.47s` (+19 test mới trong `tests/test_seg_runner.py`, 0 warning mới).
TIẾP: Lead review wp/A2-02
