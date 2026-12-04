# A5-02 DONE — Implant Catalog (`ivn/catalog.py`)
- Branch: `wp/A5-02` (chưa merge `main`). Role/Model: Hydrogen (`flash`).
- Mức kiểm chứng: **synthetic/unit** (chưa có catalog hãng/phòng khám thật).
- Đã tạo: `ivn/catalog.py`, `config/catalogs/SYNTHETIC.json`, `tests/test_catalog.py`.
- Không thêm dependency (chỉ dùng stdlib Python 3.10+, `pathlib.Path`, UTF-8).
- `CatalogItem` (frozen dataclass) + `load_catalog(path) -> list[CatalogItem]` + `load_catalog_metadata(path)`: fail closed (`CatalogError`) khi thiếu file/JSON lỗi, thiếu/sai `units` (bắt buộc `"mm"`), `items` rỗng/không phải list, thiếu trường, chuỗi rỗng/sai kiểu, `diameter_mm`/`length_mm` `<= 0`/`bool`/`NaN`/`Inf`, hoặc trùng `ref`.
- `config/catalogs/SYNTHETIC.json`: ghi rõ `SYNTHETIC_DEMO`, `not_real_clinical_products: true`, 8 kích thước mẫu (`SYNTHETIC_MFG`).
- Lệnh kiểm:
```bash
cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A5-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q
```
- Kết quả `pytest -q`: `156 passed in 2.80s` (gồm 71 test case mới ở `tests/test_catalog.py`).
TIẾP: Lead review wp/A5-02
