# I011C DONE — Pre-review A9-02 / I011 (wp/A9-02)
- Verdict: **PASS** · Model tier: `pro` subagent · Mức kiểm chứng: synthetic/unit (chưa chạy ca thật / Windows).
- Đã xác minh trên commit `7052511` đủ 6 mục I011C (2 chặn + 3 nên sửa + 1 ghi chú) được sửa đồng bộ trong cả `ivn/schema/case.schema.json` và `ivn/schema_validate.py`:
  1. Cấm measurement có đồng thời `value_mm` + `value_deg`; khóa chặt `unit` (`mm`/`deg`) và `*_unit`/`*_currency`/HU/D1–D4 trong `metrics_map`.
  2. `width_profile_row.width_mm` dùng `exclusiveMinimum: 0`; kế thừa `unmeasured` từ `case.review_status` khi dòng bỏ trống; `width_mm=null` buộc `deficit_mm=null`.
  3. Khi `value_mm`/`value_deg=null` (kể cả `draft_ai`/`under_review`) buộc các trường suy dẫn phải `null`.
  4. Nhất quán `cost` (`approved` buộc `total_vnd >= 1` + `approved=True`) và mọi mục con/`artifacts` khi ca `approved`.
  5. Chặn AI mở rộng (`gemini*`/`claude*`/`gpt*`/`system*`/`subagent*`/`ai-*`/`auto-*`, không bắt nhầm tên người `Mai`/`Hai`/`Thai`), camelCase `huValue`, và không miễn trừ `hu` trong `decision.rejected`/`dominated_by`.
  6. Đồng bộ JSON Schema thuần cho `qc_spec` (bỏ trống `registration_ok`) và `implant_section` (`graft_type="none"`).
- Đã kiểm không hồi quy `ivn.report_guard` (`unstarted` không rò `0.0`), Draft 2020-12 (`$ref`/`patternProperties`), và Windows/Py3.10+ (`pathlib`, UTF-8, `ensure_ascii=False`).
- Ghi chú cho Lead: `.venv` hiện chưa cài `jsonschema` (`None`) nên `Draft202012Validator` mới được kiểm qua bộ built-in + mock hook.
- Lệnh pytest: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A9-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Dòng cuối pytest: `250 passed in 3.08s`
TIẾP: Lead review wp/A9-02 (I011 + I011C PASS)
