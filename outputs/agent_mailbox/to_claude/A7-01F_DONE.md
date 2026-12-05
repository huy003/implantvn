# A7-01F DONE — Bước 2: hardening Decision Engine + Expert Knowledge Base (Neon XHigh)
- Model: Bước 1 Carbon `pro` (`ff3604b`, 66 xfail) + Bước 2 Neon XHigh `inherit` · Mức kiểm chứng: `synthetic/unit` · Py3.9 AST & `check_portability.py`: 0 lỗi.
| Lỗi chặn (I014R/I014N) | Sửa trong code | Contract test pass |
|---|---|---|
| `±Inf`/`NaN`/`np.float32`/`bool` ở metric, `Constraint`, `ImplantPlan`, `pareto` | `_finite_number` chung (`model.py`), `constraints.py`, `pareto.py` (không trọng số, check độ dài không `zip(strict=)`), `Candidate.to_dict` | `test_de01b_hardening.py` (8 nhóm) |
| `==`/`!=` ép `1==True` & sai kiểu sập `decide()` | Ép kiểu nghiêm ngặt `bool`/`num`/`str` & trả lý do loại (`constraints.py`) | `test_eq_ne_strict_typing_and_wrong_type_metric_isolation` |
| `_is_ai` bypass & `from_dict(None)->"None"` | Allowlist `config/reviewers.json` (`SYNTHETIC-REVIEWER-1`, fail-closed) + denylist AI lớp 2 ở `DecisionConfig`, `PlanTolerance`, `record_review`, `record_followup` | `test_approved_by_*`, `test_record_review_and_followup_enforce_*` |
| `presented` nhạy thứ tự đầu vào | Tie-break tất định `(-n_dominates, candidate.id)`, `ORDERING_RULE=front_then_dominance_count_then_id` (`engine.py`) | `test_presented_*` |
| `angle_deg` (`acos` round-trip, vec `0/NaN`), `PlanTolerance`, `graft_volume`/`catalog_ref` | `atan2(|a×b|, a·b)` (max err `4.5e-15°`), validate `PlanTolerance`, thêm `graft_volume_changed`/`catalog_ref_changed` (`corrections.py`) | `test_angle_deg_*`, `test_plan_tolerance_*`, `test_graft_volume_*`, `test_catalog_ref_*` |
| PII Việt/DICOM/list, `text=None`, `\n` `case_ref`, `bool` minutes, `int` key, tamper/`records()`/CRLF | Chuẩn hóa Unicode+`đ->d`+camelCase, chặn khóa non-`str`, `verify()->(n,last_hash)` trước `records()`/ghi, canonical JSON + `newline="\n"` + `fsync` (`store.py`) | `test_pii_*`, `test_reasons_*`, `test_int_dict_key_*`, `test_verify_*`, `test_records_and_verify_*`, `test_kb_writes_lf_only_*`, `test_case_ref_*` |
| Trùng `flagged_violation_ids`, `rejected_all` ngoài mẫu số `agreement_at_k`, generator, `k` sai | Chặn trùng (`store.py`), deduplicate + `[0,1]` rate, tính `rejected_all` vào mẫu số, `list(records)`, chặn `k` bool/float/`<=0` (`evaluation.py`) | `test_duplicate_flagged_*`, `test_agreement_at_k_*`, `test_evaluation_report_*` |
- Sửa tên người duyệt test cũ sang `"SYNTHETIC-REVIEWER-1"` (không đổi assertion): `test_de01_decision_engine.py` (L19,80,120), `test_de02_knowledge_base.py` (L13,54,56,61,73,76,79,91,93,102,103,112,113,126,128,150,154,160), `test_schema.py` (L454). Đã gỡ `@XFAIL_STEP2` ở 66/66 test `test_de01b`/`test_de02b`.
- Lệnh kiểm: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A7-01F && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest: `676 passed, 55 xfailed, 7 warnings in 10.76s` (0 xfail ở DE/KB; chỉ còn 55 xfail A2-04/A3-03).
TIẾP: Lead review từng dòng wp/A7-01F
