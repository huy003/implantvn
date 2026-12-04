# I011 DONE — A9-02 / WP-14a (`case.schema.json` + `schema_validate.py`)
- Branch: `wp/A9-02` (chưa merge `main`, chưa push). Model tier: `inherit` (Neon XHigh).
- Mức kiểm chứng: **synthetic/unit** (chưa chạy trên ca thật / máy trạm Windows).
- File tạo mới: `ivn/schema/case.schema.json` (JSON Schema Draft 2020-12), `ivn/schema_validate.py`, `tests/test_schema.py`.
- Dependency tùy chọn đề nghị Lead thêm: `jsonschema>=4.23` (MIT) — không tự sửa `requirements.txt`; `ivn/schema_validate.py` có bộ kiểm tra cấu trúc Draft 2020-12 + ngữ nghĩa zero-dependency đầy đủ và tự chạy thêm `Draft202012Validator` khi `jsonschema` có mặt.
- Bảo đảm fail-closed: `schema_version`, `case_id` (`IVN-...`), `coordinate_frame="CBCT_LPS"`, đơn vị chuẩn (`mm`, `mm3`/`cm3`, `deg`, `VND`), trạng thái khớp `ivn.review`; thực thi `null != 0` ở trường chưa đo; chặn `NaN`/`Inf`, PHI, khóa/nhãn định lượng HU/D1–D4, AI duyệt; tương thích JSON round-trip và `ivn.report_guard`.
- Lệnh kiểm lại:
```bash
cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A9-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q
```
- Kết quả `pytest -q` (dòng cuối): `191 passed in 2.86s` (85 test cũ + 106 test mới).
TIẾP: Carbon thực hiện I011C kiểm sơ bộ wp/A9-02
