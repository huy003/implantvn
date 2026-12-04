# I012 DONE — A9-03 / WP-06 (`ivn/bone_quality.py`)
- Branch: `wp/A9-03` (worktree `../implantvn-wt/A9-03`, chưa merge `main`).
- Model tier: `flash` (Hydrogen role). Mức kiểm chứng: `synthetic/unit`.
- Files created/updated: `ivn/bone_quality.py`, `tests/test_bone_quality.py`, `outputs/agent_mailbox/to_claude/I012_DONE.md`.
- Đã sửa đủ 4 mục I012C: (1) `_normalize_text` loại `Cf`, ánh xạ homoglyph Cyrillic/Greek, NFKC rồi bỏ `Mn` dư thừa (chặn `H\u200bU`, `D\u200b1`, `a\u200bi`, `\u041dU`, `H\u0301U` mà vẫn giữ tiếng Việt/BS. Ái); (2) chặn `gray/grey value` & `density` định lượng ở cả khóa lẫn chuỗi (`mean_grey`, `density=800`, `gray_value=700`); (3) chặn `D-1..D-4`, `D 1..D 4`, camelCase (`meanHUvalue`, `meanHu`, `typeD2`, `densityD1`), `H.U.`, `Zarb`, `Q&B`, `bone/density class I..IV` (giữ nguyên `Angle Class I`, `tiểu đường type 2`); (4) quét `bytes`/`bytearray` và chặn khóa không phải `str` trước `sorted()` trong `from_dict`.
- Dependency mới: không (chỉ Python stdlib, tương thích 3.10+).
- Lệnh kiểm:
```bash
cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A9-03 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q
```
- Kết quả (`pytest -q` dòng cuối): `208 passed in 2.52s`
TIẾP: Carbon thực hiện I012C kiểm lại wp/A9-03 trước khi Lead review.
