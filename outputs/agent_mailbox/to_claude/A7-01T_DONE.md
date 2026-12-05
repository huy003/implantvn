# A7-01T DONE — Bước 1 của A7-01F: contract hardening Decision Engine + KB (Carbon)
- File tạo mới (không sửa test/code cũ):
  - `tests/contracts/test_de01b_hardening.py` (23 test item, đều `@pytest.mark.xfail(strict=True)`)
  - `tests/contracts/test_de02b_hardening.py` (43 test item, đều `@pytest.mark.xfail(strict=True)`)
- Bao phủ đủ lỗi chặn I014R/I014N:
  - DE-01b: `±inf`/`np.float32('nan')`/`bool` ở constraint/objective/Plan/Constraint, scalar `np.int64`/`np.float32`, `==`/`!=` nghiêm ngặt (`1!=True`), `approved_by` allowlist (`config/reviewers.json` với `SYNTHETIC-REVIEWER-1`) + denylist AI + `from_dict(None)`, `presented` bất biến hoán vị & tie-break theo `Candidate.id`.
  - DE-02b: `angle_deg` 1000 trục xiên sau JSON round-trip, vector `0`/`NaN`/`Inf`, `PlanTolerance` `NaN`/`Inf`/`bool`, `reasons.text=None`, `graft_volume_mm3` (`None<->float`) & `catalog_ref`, PII tiếng Việt có/không dấu/DICOM/`list[dict]`, dict khóa `int`, `verify()->(n, last_hash)`, `records()` chống tamper/JSON vỡ/non-UTF8, ép `\n` giả lập Windows CRLF, allowlist `reviewer`/`by`, `flagged_violation_ids` trùng, `rejected_all` trong mẫu số `agreement_at_k`, generator cho `evaluation_report`, `k=True`/`1.5`/`<=0`.
- Kiểm AST Python 3.9 (`ast.parse(..., feature_version=(3, 9))`) + `scripts/check_portability.py`: 0 lỗi.
- Lệnh kiểm: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A7-01F && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest: `610 passed, 121 xfailed, 8 warnings in 8.35s` (66 test mới đều `xfailed`, 0 `xpassed`, 0 `failed`).
TIẾP: Neon làm A7-01F bước 2
