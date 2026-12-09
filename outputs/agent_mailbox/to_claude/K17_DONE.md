# K17_DONE - spline ống đối chiếu BSR + offset mesh SDF (synthetic; chưa chạy Windows/ca thật)
- Nhánh `wp/K17`. Mới: `ivn/mesh_offset.py`, `tests/test_mesh_offset.py` (10), `tests/test_canal_bsr.py` (12), `scripts/bench_canal_bsr.py`, `scripts/bench_mesh_offset.py`, `docs/knowledge/K17.md`. Sửa: `ivn/canal.py` (thêm `end_ghost`, `CanalPath.bsr_reproduction`).
- Không sửa planner/adapter/sinus*/reg*/contracts/mesh_ops.
- Spline: GIỮ mặc định centripetal + ghost tuyến tính. Opt-in `end_ghost="reflect_index"` + alpha=0 khớp công thức cơ sở BSR (1e-12). Mặc định bit-identical (test tobytes + 48 mảng trước/sau khớp từng byte).
- Số đo (mô phỏng công thức đã giải mã, KHÔNG phải chạy BlueSky): lệch mặc định-BSR 0.01-0.05 mm (cung/S/đoạn ngắn), 0.26 (thưa), 0.79 (không đều); |Δ clearance| tới 0.02 / 0.22 / 0.77 mm. 300 polyline không đều: tự cắt 1.7% (mặc định) vs 3.0% (BSR), overshoot TB 0.46 vs 0.66 mm.
- Offset: SDF lưới chính xác tới tam giác (Ericson) + dấu đếm giao tia + marching TETRAHEDRA (repo không có marching cubes/skimage; khác FlyingEdges của BSR, ~2x số mặt). Không decimate; hằng 1.1x chỉ ghi quan sát.
- Cận sai số: lỗi phi đỉnh <= spacing/2 (chứng minh Lipschitz); đo thật Hausdorff cầu/hộp <= 0.06 mm tại s=0.5, ~0.004-0.011 tại s=0.125. Cầu r=10, s=0.25: 5.5 s, 238k mặt.
- Fail closed: NaN, mesh hở/suy biến/pháp tuyến ngược, offset 0 hoặc âm khi chưa cho phép, lưới > max_voxels, khối lượng tính > max_pair_evals, tia không nhất quán, kết quả rỗng. offset/spacing bắt buộc.
- Test: toàn bộ `python -m pytest -q -p no:cacheprovider` = 2005 passed, 0 failed (894 s). `scripts/check_portability.py` trên file sửa: 0 vi phạm; cú pháp Python 3.9 kiểm bằng ast.
- Lead nên duyệt: chọn marching tetrahedra thay marching cubes; module chưa nối vào guide/planner.
