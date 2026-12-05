# A2-04b DONE — Từ chối ndarray trần không affine trong ivn/sinus.py (đồng bộ A4-02)
- Nhánh: `wp/A2-04b` | Model: Step 1 `pro` (Carbon, `28520c9`) + Step 2 `inherit`/Neon XHigh | Mức kiểm chứng: `synthetic/unit` (chưa chạy Windows/ca thật).
- File đã sửa: Step 1 `tests/contracts/test_wp04b_sinus.py` (`28520c9`, giữ nguyên 0 diff ở Step 2); Step 2 `ivn/sinus.py`, `outputs/agent_mailbox/to_claude/A2-04b_DONE.md`.
- Thay đổi (`ivn/sinus.py`): trong `_unpack_and_validate_mask`, `np.ndarray` trần có `explicit_affine is None` lập tức raise `GeometryError` bọc thành `SinusError` (`thiếu affine cho mask ndarray trần; hãy bọc bằng LabelMap hoặc truyền bone_affine/sinus_affine tường minh`); giữ nguyên đường `LabelMap`, đối tượng `.data`/`.affine`, và `ndarray` + `bone_affine`/`sinus_affine` qua `ivn.geom.grid.assert_affine_matches`; cập nhật docstring đồng bộ `A4-02` (`ivn/geom/geometry.py`).
- Bảo toàn 0 diff: `tests/contracts/test_wp04b_sinus.py`, `tests/test_sinus_extra.py` (16/16 pass nguyên trạng), `ivn/geom/*`.
- Lệnh kiểm: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A2-04b && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest: `869 passed, 59 xfailed in 43.72s` (0 failed, 0 warnings; 20/20 `test_wp04b_sinus.py` + 16/16 `test_sinus_extra.py` pass).
- Portability & Py3.9 AST: `scripts/check_portability.py ivn/sinus.py` exit 0 (`OK: 0 portability violations found.`); `ast.parse(..., feature_version=(3, 9))` OK.
TIẾP: Lead review wp/A2-04b
