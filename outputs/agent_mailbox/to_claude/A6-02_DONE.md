# A6-02 DONE — Clinician-drawn graft region (`ivn/graft_region.py`)
- Nhánh: `wp/A6-02` (Step 1 `1cf2946` Carbon/`pro` + Step 2 Neon XHigh/`inherit`). Mức kiểm chứng: **synthetic/analytic-unit** (chưa chạy Windows/ca thật).
- Files created: `ivn/graft_region.py`, `tests/test_graft_region.py` (Step 1, 0 diff ở Step 2), `outputs/agent_mailbox/to_claude/A6-02_DONE.md`. Bảo toàn 0 diff: `ivn/geom/*`, `ivn/mesh_io.py`, `ivn/mesh_qc.py`.
- Nội dung: `GraftRegionError`, `mesh_to_occupancy`, `load_graft_mesh_to_occupancy` (qua `ivn.mesh_io`/`mesh_qc`), `plan_graft_from_mesh` (ủy quyền tuyệt đối `planned_augmentation`); kiểm 2-manifold kín + half-edge ngược chiều + thể tích có dấu > 0; `+z` ray-casting SoS + trọng số biên đối xứng 0.5 + chỉ mục lưới 2D phân lô (`numpy`+`scipy`, Python 3.9+/NumPy 1.26+, không ngưỡng mặc định).
| Phép đo synthetic (`supersample=5`) | Giải tích | Đo được | Sai số / Bộ nhớ |
|---|---|---|---|
| Hộp 7×8×6 mm (STL/PLY/OBJ, std & flip) | 336.000 mm³ | 335.576 mm³ | -0.13% (flip 0.00%) |
| Hộp xoay 30° 6×8×5 mm (SE(3)) | 240.000 mm³ | 241.875 mm³ | +0.78% |
| Icosphere R=3.5 mm (subdiv 3, 1280 tris) | 179.594 mm³ | 178.068 mm³ | -0.85% |
| R46 planned graft (std / flip / ss=1) | 72.000 mm³ | 71.112 mm³ | -1.23% (flip 70.152; ss=1 74.280) |
| CBCT `600³` box 7×8×6 mm (`tracemalloc`) | 336.000 mm³ | 336.118 mm³ | +0.04%; peak occ/plan `11.34 MiB` (<100 MiB) |
- Lệnh kiểm: `PYTHONPATH=. ../../implantvn/.venv/bin/python -m pytest -q` · `scripts/check_portability.py ivn/graft_region.py`
- Output dòng cuối: `885 passed, 59 xfailed in 60.95s (0:01:00)` (17/17 `tests/test_graft_region.py`, 0 warnings); `check_portability.py`: `OK: 0 portability violations found.`; Python 3.9 AST OK.
TIẾP: Lead review wp/A6-02
