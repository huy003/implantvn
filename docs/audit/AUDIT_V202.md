# AUDIT-V202 — thanh tra độc lập V2-02 (`f3881a0`, gốc `01db266`)

**VERDICT: FAIL** — chưa merge `team/V2-02` lên `main`. P0: không thấy. P1: 3. P2: 5.
Ngày 14/12/2026, Claude (khác hãng với `codex4`), macOS. `import ivn` trỏ đúng worktree `AUDIT-V202`. Không sửa code sản phẩm.

## P1
1. **Tiếp xúc đúng 0 mm kiểu đỉnh–mặt làm phép đo ném lỗi (hồi quy).** `_measure_pair` gọi `_overlaps(crown, other, ())` (`ivn/crown_eval.py:256`), không có trục đỡ để chứng nhận tách. Hộp đứng một đỉnh trên tấm, 4/4 pose: `CrownError: Indeterminate boundary contact`. `evaluate_crown_contacts` ở `01db266` trả depth 0 cho đúng 4 ca đó. Lỗi ném ra là `CrownError`, không phải `CrownEvalError`. Chạm mặt–mặt, cạnh, đỉnh của hai hộp cùng hướng thì đúng.
2. **Bước ghép cổ trả lưới tự cắt.** `stitch_cervical_band` (`ivn/crown_bottom.py`) chỉ kiểm giao giữa hai patch trước khi ghép, không kiểm dải ghép với patch. Fuzz viền lệch/chồng cao độ: 3/213 ca được chấp nhận có tam giác đâm xuyên; kín, đa tạp, thể tích dương nên mọi kiểm sau đều qua. Fuzz viền đúng thứ tự cao độ: 0/397.
3. **Kiểm lại thành sau ghép không chạy được với mẫu mặt trong.** `audit_cervical_join` đo `inner_wall_lps` tới lưới đã ghép. Mẫu nằm trên mặt trong (patch đáy) cho khoảng cách 0; mẫu trong hốc bị coi là nằm ngoài. Mão có hốc, thành đỉnh 1,0 mm (trước ghép đo 0,99): `Insufficient wall after join`. Phantom của V2-02 chỉ ghép khối đặc, nên mẫu ở giữa vật liệu. Cũng vì vậy con số sau ghép không phải bề dày thành của mão.

## P2
1. **vtk_boolean/vtk_loop, toán hạng nhiều vỏ:** mão có hốc kín + khối rời nằm trong phần vật liệu → `cannot classify empty filter output as nested`; `01db266` trả đúng (2 thành phần union, 3 difference).
2. **Ghép cổ không chạy trên viền cắt từ răng thật:** 12 lát cắt (6 mỗi hàm, ROI chưa decimate) đều bị từ chối: thứ tự góc (`Rim winding or angular order`), nhiều hơn một viền, hoặc patch giao nhau. Fail closed. Quét góc quanh trọng tâm đòi viền đơn điệu tuyệt đối; viền bậc thang voxel không đạt.
3. **Đo với IOS thật bị từ chối 3/4 lưới** (`Invalid neighbour surface`: 4–5 mặt suy biến, 1–4 đỉnh không đa tạp). Nhánh "lưới hở" chưa dùng được trên scan thật khi chưa có bước làm sạch.
4. **Tốc độ:** `measure_mesh_contacts` hai nhãn trên ROI 10–15k mặt mất 66–211 s (Python). `evaluate_crown_contacts` 64–305 s (gốc 291–501 s trong lượt đo này; máy đang tải, không kết luận nhanh/chậm hơn).
5. **Chưa nối luồng chính:** `measure_mesh_contacts` và `cervical_join` không có nơi gọi trong pipeline/Slicer (CLAUDE.md, mục Chuyển giao).

## Đã kiểm, đạt
- **P3-1 không bị nới:** diff `test_audit_a1139.py` chỉ bỏ marker xfail và sửa docstring. Quét nghiêng 0–0,6: bước dịch giữa hai đỉnh kề từ 0,205 mm (gốc) còn ≤0,101 mm, độ dốc ≤0,35.
- Đánh đổi của ramp ×1,5: ca nghiêng 0, khe đáy 0,8 mm, trước sửa được (112 bước) nay báo quá giới hạn dịch. Fail closed.
- Khe hộp xoay bất kỳ (60 pose, 8 cấu hình) đúng; ID tắt/thiếu/đảo thứ tự, lưới hở không dấu, pháp tuyến đảo bị từ chối.
- Decimate bất biến khi hoán vị đỉnh/mặt, giữ đúng đỉnh khóa. Bờ đáy chỉ định giữ nguyên từng bit (M2).
- Diff không đổi ngưỡng vật liệu hay G1–G3.
- `vtk_boolean` với hai răng chồng nhau (real_upper): gốc nối hai vỏ giao nhau thành "union", bản mới từ chối. Đây là cải thiện.
- Có sẵn từ gốc, không tính cho V2-02: `vtk_boolean`/`vtk_loop` làm PythonSlicer thoát bất thường trên ROI real_lower.

## Ca thật (PythonSlicer 3.9.10, UTF-8; ROI răng từ mask DentalSegmentator, hàng xóm/đối diện giả)
| | real_lower (0,2 mm) | real_upper (0,35 mm) |
|---|---|---|
| Mặt ROI → decimate | 11652 → 10486 | 16508 → 14858 |
| Xuyên đặt trước 0,30 / 0,01 mm | đo đúng | đo đúng |
| Sửa va chạm (đối diện giả) | dịch 0,01, thành 1,18, bờ 0,010 (lưới decimate, không profile) | chưa có kết quả hợp lệ: mẫu trong của probe đặt ngoài lưới / thiếu profile |
| carve SDF union/difference | chạy, kín | chạy, kín |
| carve vtk_* | thoát bất thường (gốc cũng vậy) | từ chối |

## Nguồn đối chiếu
- BSR: `R_G2_crown_bottom_L3.md`; `functions.sqlite` `BSP_CAD.dll!18003d3f0`, `1801726e0` (thành công tra cứu tách khỏi cờ), `18024b3b0` (offset nhân hằng `DAT_180e23048`; không tự đọc byte hằng); `unique_binaries.csv` khớp SHA256 `0A36E0CD…`, `C0CF729C…`. `180108510`, `180049e00`, `18004ae70` chỉ xác nhận tồn tại; `1400ecaf0` và `wizard.xml` không mở lại.
- OSS: `DentCraft/.../contacts.rs` (dấu theo normal gần nhất; bản mới dùng winding), `crown.rs::stitch` (ghép hai vòng đã lấy mẫu theo góc — ImplantVN áp lên viền lưới bất kỳ, giải thích P2-2); `CrownBench/evaluators.py` (khe viền = trung bình/cực đại khoảng cách tuyệt đối).

## Test
`tests/test_audit_v202.py`: 91 passed, 8 xfail strict (P1-1 ×5, P1-2, P1-3, P2-1). Nhóm crown/decimate/guide_body/a1139/v2_02/v202 trên `.venv`: 281 passed, 1 skipped, 7 xfailed (chạy trước khi thêm probe P2-1). `check_portability.py`: 0 vi phạm. Chưa chạy toàn bộ repo, GUI, Windows.
