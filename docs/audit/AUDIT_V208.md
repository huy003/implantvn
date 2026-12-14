VERDICT: FAIL — P0: 0 · P1: 1 · P2: 4

# AUDIT-V208 · thanh tra độc lập `team/V2-08` (`f4f463e`, so với `73459bb`)

Mức kiểm chứng: synthetic (`.venv`) + PythonSlicer 3.9.10 UTF-8 trên `real_lower`/`real_upper` (máy dev macOS). Chưa chạy Windows, chưa nghiệm thu lâm sàng. Không sửa mã sản phẩm, không push. `ivn.__file__` ở cả hai môi trường trỏ về worktree AUDIT-V208.

## P1-1 · Cổng block-out mới báo tự giao giả, chặn máng trước đó xuất được (đường UI chính)

`ivn/guide_body.py` gọi `measure("block_out", …)` → `insertion.check_prepared_surface` cho MỌI lần dựng `undercut="block"`, kể cả khi không bật decimate/hug. Cổng dùng `mesh_ops._brush_intersection_count`: hai tam giác gần đồng phẳng chung đúng một đỉnh chỉ được loại khi phép kiểm "cùng một phía" đúng nghiêm ngặt, nên vùng phẳng (nhiễu ~1e-8 mm) bị tính là tự cắt.

So sánh A/B bằng `run_guide_from_pose` (đường nút xuất/xem thử của Slicer), 7 pose mỗi hàm (p0, dịch ±0,6 mm gần–xa, 0,6 mm má–lưỡi, sâu 0,7 mm, nghiêng ±6°):

| Ca | Chế độ | Pose | `73459bb` | `f4f463e` |
|---|---|---|---|---|
| real_lower | xuất 0,23 | dịch −0,6 gần–xa | đạt, 37928 mặt, 1 mảnh, STL 0 cặp | CHẶN: LPS 1 cặp, STL 0 |
| real_lower | xuất 0,23 | nghiêng +6° | đạt, 40040 mặt, 1 mảnh, STL 0 cặp | CHẶN: LPS 1 cặp, STL 0 |
| real_lower | xem thử 0,38 | dịch 0,6 má–lưỡi | đạt, 15164 mặt, 1 mảnh, STL 0 cặp | CHẶN: LPS 0, STL 1 cặp |
| real_lower | 0,22 | dịch 0,6 má–lưỡi | đạt, 44336 mặt, 1 mảnh, STL 0 cặp | CHẶN: LPS 1 cặp, STL 0 |

Tổng: 4/29 lần dựng đạt ở bản cũ bị chặn ở bản mới (24 lần ở 0,23/0,38 có 3; 5 lần ở 0,22 có 1). `real_upper` không mất ca nào; ở 0,22 nghiêng +6° lý do chặn đổi từ thân mỏng sang "tự cắt".

Đã phân loại từng cặp bị cờ ở cả 4 ca: tất cả chung đúng 1 đỉnh, góc pháp tuyến < 0,0001°, cạnh đối diện không cắt tam giác kia, độ chồng trong mặt phẳng 0,0 mm. Tức là dương tính giả.

Tái lập synthetic: `tests/test_audit_v208.py::test_flat_fan_sharing_one_corner_is_not_an_intersection` (xfail strict) — hai tam giác ở hai cung góc rời nhau quanh đỉnh chung vẫn bị đếm 1.

Hướng sửa (cho thợ, chưa làm): với cặp chung một đỉnh và đồng phẳng trong dung sai số học, quyết định bằng phép tách trong mặt phẳng (mở rộng `_separated_projection` cho trường hợp chỉ tiếp xúc tại đỉnh chung); thêm hồi quy A/B trên `run_guide_from_pose` nhiều pose. Lưu ý `hug_mesh` và cọ lưới dùng cùng hàm đếm.

## P2

1. **Đường nướu lấy mẫu dày bị từ chối.** `suggest_guide_curve` đòi ID giữ cuối = mẫu cuối, trong khi bộ lọc 0,3 mm (đúng theo BSR) không ép điểm đuôi. Mẫu cách 0,1 mm: n=101 đạt, n=102/103/104 bị "Không đủ mốc". Fail-closed, chưa nối UI. Test `test_dense_gingival_trace_is_accepted` (xfail).
2. **Giảm mặt bị giới hạn âm thầm.** `_collapse_locks` chỉ để một tập đỉnh độc lập được dịch: icosphere xin giữ 50 % / 25 % chỉ đạt 69,2 % (`no_valid_collapse`), bản cũ đạt đúng 50 % / 25 %. Không ném lỗi. Test `test_decimation_reaches_requested_fraction` (xfail).
3. **Chưa nối Slicer UI.** `gingival_curve`, `decimate`, `hugging` chỉ có ở `run_guide_pipeline`; `guide_export_panel.py` chỉ truyền vòng tay, đường từ pose không dùng ba thứ này (trái `CLAUDE.md` mục 2 về nối pipeline + UI). Mốc nướu trên ca thật là mô phỏng từ vòng crop, không phải mốc IOS vẽ tay.
4. **Bước hug chưa được chứng minh trên ca thật.** Ở 0,23 dịch đỉnh tối đa 0,00043–0,00047 mm, thoát `good_enough` sau 1 vòng: gần như không làm gì. `surface_feature_locks` dùng ngưỡng cứng ≥90° không nhãn nguồn; nếp 45–89° không khóa hình học (thử hug nếp 60–89° chưa thấy trôi).

## Bốn mục phạm vi

| Mục | Đã thử | Kết quả |
|---|---|---|
| R11-GUIDE-CURVE-SUGGEST | đầu cung, qua đường giữa, cung cấp ngược, vòng tự cắt, thiếu mốc vị trí, sai hàm, mốc xa lưới, 5 pose, sửa tay hỏng (tự cắt, 2 điểm, NaN, chuỗi, ngoài lưới) | đạt; sửa tay luôn thắng, hỏng thì chặn, không rơi về gợi ý. P2-1. Không kiểm mốc có nằm trên IOS dọc trục lắp (vòng là lăng trụ nên không đổi vùng cắt) |
| R-12-07 | nếp lõm 95°+ và biên qua 5 pose, cầu tự xuyên vẫn kín, trùng đỉnh float32, hug với mask sai kiểu | khóa biên/nếp 0 mm; tự xuyên và STL float32 bị chặn. P1-1, P2-2, P2-4 |
| R14-GUIDE-COMPONENT-FILTER | 12+12, 80+12+12, đốm sát ống và đốm xa trên trường, 5 pose | báo đúng số mảnh, 0 xóa theo mặt; đốm xa bị bỏ, đốm sát ống giữ (rồi bị cổng một mảnh chặn) |
| R-27-02 | x = 0/0,30/0,31/0,62, 5 pose, ID vector | ID điểm và vector ghép 0/2/3, quan sát BSR 0/1/2, không lệch. Pseudocode `140b09d30` xác nhận con trỏ vector trễ một bản ghi và ngưỡng so với điểm giữ cuối |

`V2-04`, `V2-07`: toàn bộ test và audit cũ vẫn đạt.

## Chạy lại

- `.venv`, `-n 1`, 1 luồng BLAS: V2-08 + V2-04 + audit_v204 + V2-07 + audit_v207 + test_guide* → **322 passed, 4 skipped, 2 xfailed** (khớp DONE).
- `tests/test_audit_v208.py` → **57 passed, 3 xfailed** (3 xfail = P1-1, P2-1, P2-2).
- PythonSlicer, luồng của thợ ở 0,23, gợi ý và sửa tay, cả hai hàm: khớp số DONE (STL 1 mảnh, 0 cặp tự giao; 38680→37732, 49056→48298, 38496→37610, 49036→48310; thành mỏng nhất 2,61–2,70 mm; khe trường quét 0,184–0,185 mm).
- Đối chứng 0,20 và 0,22 của DONE: cùng trạng thái chặn (thân mỏng 1,8173/2,6125 mm ở 0,20; ở 0,22 hàm trên chặn vì 1 cặp "tự cắt" LPS, STL 0 cặp).
- `check_portability.py` → 0 vi phạm. `check_wp_gate.py --wp AUDIT-V208 --base team/V2-08` → OK.

## Ghi chú không tính lỗi

- DONE ghi "thứ tự cung như guideBuilder.ts": file đó không có logic FDI; thứ tự FDI là của `arch_ordinal` nội bộ.
- Bằng chứng ca thật của DONE không chạy `run_guide_from_pose`, nên không thấy P1-1; "1 cặp nghi tự giao hàm trên ở 0,22 dù STL 0 cặp" trong DONE cùng kiểu dấu hiệu với P1-1.
- 0,30 mm bị chặn ở cả hai bản (cận lưới), không phải hồi quy.
