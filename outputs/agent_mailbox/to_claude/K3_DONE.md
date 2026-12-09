# K3_DONE — sleeve guide + độ sâu khoan (SYNTHETIC)
File: ivn/guide.py, ivn/mesh_io.py (+write_stl_binary), tests/test_guide.py, docs/knowledge/K3.md
Lệnh: `python -m pytest -q tests/test_guide.py tests/ -k "mesh_io or guide"` -> `31 passed, 1653 deselected in 7.09s`
check_portability OK; ast feature_version=(3,9) OK.
| Đáp án giải tích | Kỳ vọng | Đo |
|---|---|---|
| ref–platform (xiên, lip 1.5) | 8.5 | 8.5 |
| độ sâu 10+3+4+1.5+0.5 | 19.0 | 19.0 |
| điểm góc ngoài thân | 5.0 | 5.0 (tol 1e-12) |
| điểm trong / trục | -1.0 / -2.0 | khớp |
| thể tích mesh n-giác | ½n sin(2π/n)Σr²h | rel 1e-9 |
Benchmark: 100k đỉnh 0.008 s; 1M 0.098 s. Sai số thể tích vs πr²h: n=32 0.64%, n=128 0.04%.
Mức kiểm chứng: synthetic. Định nghĩa: offset = platform -> mặt DƯỚI sleeve; tham chiếu = đỉnh lip.
Chỉ-đỉnh không có cận dưới (lower_bound None); cần faces để kết luận.
TIẾP: thân guide từ IOS (cần quyết định dependency), kiểm mũi khoan vs dây thần kinh/xoang dùng tip_point_lps, nối vào planner/K4.
