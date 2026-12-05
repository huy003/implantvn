# A5-03b DONE — Implement `ivn/crown.py` (F08 mão ảo & tiếp xúc tĩnh)
- Branch: `wp/A5-03b` | Model/Role: `inherit` / Neon XHigh | Mức kiểm chứng: **synthetic/analytic-unit** (chưa ca thật)
- Files: `ivn/crown.py`, `tests/test_crown_extra.py`, `tests/contracts/test_wp08_crown.py` (chỉ gỡ xfail), `outputs/agent_mailbox/to_claude/A5-03b_DONE.md`
- Core: `generate_virtual_crown` (watertight `V-E+F=2`, outward, exact `(b_hat,m_hat,a_hat)`), `signed_distance_mesh_to_mesh` (Ericson v2tri + edge-edge + Van Oosterom-Strackee winding + Möller-Trumbore + adaptive area), `analyze_crown_contacts` (`mesh_io`+`mesh_qc`+`check_units` fail-closed, 0 ngưỡng mặc định)

| Kịch bản giải tích (`CBCT_LPS`, mm) | Giải tích | Đo được | Sai số | Ghi chú |
|---|---|---|---|---|
| Phantom occlusal (`+1.50`/`0.00`/`-0.80`) | `+1.50` / `0.00` / `-0.80` | `+1.500000` / `0.000000` / `-0.800000` | `0.00e+00` | `pen=F/F/T`; witness `(0,0,-12)` |
| Phantom mesial / distal proximal | `+0.50` / `+0.50` | `+0.500000` / `+0.500000` | `0.00e+00` | `None` khi bỏ qua mesh kế cận |
| Two-sided pyramid / Skew edge-edge | `-0.80` / `+1.50` | `-0.800000` / `+1.500000` | `0.00e+00` | 0 đỉnh crown trong pyramid; v2tri>5 mm |
| Contact area (`gap=+0.15`, `tol=0.05`/`0.25`) | `0.00` / `103.00` mm² | `0.0000` / `103.0000` mm² | `0.00e+00` | `99.0` mặt nhai + `4.0` thành bên |
- Portability/AST: `scripts/check_portability.py ivn/crown.py` -> `OK: 0 portability violations found.`; Py3.9 AST & NumPy 1.26+ OK
- Test cmd: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A5-03b && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest: `937 passed in 42.84s` (0 failed, 0 xfailed, 0 warnings; `test_wp08_crown.py`: 68/68; `test_crown_extra.py`: 10/10)
TIẾP: Carbon thực hiện A5-03bR kiểm chéo wp/A5-03b, sau đó Lead review từng dòng
