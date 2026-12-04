# I011 DONE — A9-02 / WP-14a (`case.schema.json` + `schema_validate.py`)
- Branch: `wp/A9-02` (chưa merge `main`, chưa push). Model tier: `inherit` (Neon XHigh).
- Mức kiểm chứng: **synthetic/unit** (chưa chạy trên ca thật / máy trạm Windows).
- File: `ivn/schema/case.schema.json` (Draft 2020-12), `ivn/schema_validate.py`, `tests/test_schema.py`.
- Dependency tùy chọn đề nghị Lead thêm: `jsonschema>=4.23` (MIT) — không sửa `requirements.txt`; bộ kiểm tra Draft 2020-12 + ngữ nghĩa zero-dependency tích hợp sẵn (có `patternProperties`, tự kích hoạt `Draft202012Validator` khi cài).
- Đã khắc phục đủ 6 mục I011C: (1) cấm measurement có đồng thời `value_mm` & `value_deg`, ràng buộc chặt `unit` (`mm`/`deg`) và `*_unit`/HU/D1–D4 trong `metrics_map`; (2) `width_mm` dùng `exclusiveMinimum: 0`, kế thừa trạng thái chưa đo từ case, `width_mm=null -> deficit_mm=null`; (3) `value=null` cấm trường suy dẫn (`value_after_budget_mm`, `discretization_mm`...) kể cả `draft_ai`/`under_review`; (4) nhất quán `cost` và mọi mục con khi `review_status="approved"`; (5) chặn AI mở rộng (`gemini*`/`claude*`/`gpt*`/`system*`/`subagent*`/`ai-*`/`auto-*`, không bắt nhầm tên người Mai/Hai/Thai) + camelCase `huValue`/`boneTypeD2` + không miễn trừ `hu`; (6) đồng bộ JSON Schema thuần cho `qc_spec` (bỏ trống `registration_ok`) và `implant_section` (`graft_type="none"`).
- Lệnh kiểm lại:
```bash
cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A9-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q
```
- Kết quả `pytest -q` (dòng cuối): `250 passed in 2.98s` (85 test cũ + 165 test schema & regression).
TIẾP: Carbon thực hiện lại I011C kiểm sơ bộ wp/A9-02
