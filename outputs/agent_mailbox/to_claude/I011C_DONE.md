# I011C DONE — Pre-review A9-02 / I011 (wp/A9-02)
- Verdict: **CHANGES-REQUESTED** · Model tier: `pro` subagent · Kiểm chứng: synthetic/unit (đã kiểm `report_guard`, Draft 2020-12, Windows/Py3.10+).
- `ivn/schema_validate.py:590-593` & `ivn/schema/case.schema.json:596-603` — Lỗ hổng unit: measurement có cả `value_mm` và `value_deg` (dù một là `null`) lọt kiểm tra `unit` (nhận `cm3`/`mm3`/`deg` sai); thêm `metrics_map` cho `density_unit='HU'` qua `_walk_global_guards` — **chặn**.
- `ivn/schema/case.schema.json:798` & `ivn/schema_validate.py:615-635` — Lỗ hổng `null != 0`: `width_profile_row.width_mm` dùng `minimum: 0` nên `width_mm=0.0` khi `axis_in_bone=True` vẫn pass (kể cả ca `not_started` nếu dòng bỏ trống `review_status`), và `width_mm=None` vẫn nhận `deficit_mm=0.0` — **chặn**.
- `ivn/schema_validate.py:569-586` & `ivn/schema/case.schema.json:700-738` — Khi `measurement.review_status` là `draft_ai`/`under_review` mà `value_mm=None`, vẫn nhận `value_after_budget_mm=0.0` và `discretization_mm=0.0` — **nên sửa**.
- `ivn/schema_validate.py:756-777,792-816` & `ivn/schema/case.schema.json:1676-1776` — `cost` `approved` vẫn nhận `total_vnd=None`; `cost` `not_started` vẫn nhận `approved=True`; ca `approved` vẫn nhận `cost`/`decision`/`bone_quality`/`artifacts` ở trạng thái `rejected`/`not_started` — **nên sửa**.
- `ivn/schema_validate.py:151-175,216-218,443` — `_AI_PREFIXES` thiếu `gemini-`/`claude-`/`gpt-`/`system-` nên `approved_by='gemini-4'` lọt; camelCase `huValue` lọt `_FORBIDDEN_BONE_KEY_RE`; `decision.rejected` miễn trừ cả key `'hu'` — **nên sửa**.
- `ivn/schema/case.schema.json:422-438,1006-1019` — `qc_spec` bỏ trống `registration_ok` lọt `registration_tre_mm=0.0` ở JSON Schema thuần; `implant_section` thiếu `if graft_type=='none' then graft_volume_mm3: null` (chỉ chặn ở `schema_validate.py:654`) — **ghi chú**.
- Tương thích `ivn.report_guard` (`unstarted` không rò `0.0`), UTF-8/`pathlib`/`ensure_ascii=False`/Py3.10+/Windows đều đạt; lưu ý `.venv` chưa cài `jsonschema` nên `Draft202012Validator` mới chỉ kiểm qua mock — **ghi chú**.
- Lệnh pytest: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A9-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Dòng cuối pytest: `191 passed in 2.81s`
TIẾP: Neon sửa các mục chặn/nên sửa trên wp/A9-02 rồi Carbon chạy lại I011C trước khi Lead kiểm.
