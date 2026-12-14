VERDICT: PASS (0 P0, 0 P1, 2 P2 còn mở)

# AUDIT-V204: kiểm chéo độc lập `team/V2-04` (`a540aaa`, gốc `fefbab5`)

Ngày 14/12/2026. Không sửa `ivn/`, `slicer/`, `config/`. Thêm `tests/test_audit_v204.py`. Mức kiểm chứng: kỹ thuật trên macOS (synthetic + 2 ca mẫu trong Slicer 5.8.1); **chưa** chạy Windows, **chưa** nghiệm thu lâm sàng.

`import ivn` trỏ đúng worktree `AUDIT-V204` ở `.venv` (Python 3.14.6) và `PythonSlicer` (3.9.10).

`git diff main..HEAD` còn hiện phần đảo ngược V2-02 vì `main` đã đi tiếp. Diff thật của V2-04 là `fefbab5..HEAD` (6 file). `git merge-tree main HEAD` không xung đột.

## Lỗi còn mở (xfail strict)

### P2-1: một trục đảo lọt cổng hàm khi có nhiều implant
`ivn/guide_pipeline.py`, `check_jaw_orientation`: kiểm PCA dùng `not np.any(axes @ normal < 0)`, chỉ cảnh báo khi **mọi** trục đều ngược. Ví dụ hàm trên, trục `[+z, +z, +z, -z]` → `CONSISTENT` (điểm 0,75); `[+z, -z]` → `CONSISTENT` (0,5). Chạy pipeline 2 sleeve có 1 trục đảo: cổng hàm và cổng sleeve đều qua; lần thử synthetic bị chặn sau đó bởi cổng độ dày thân (lý do khác). Chỉ tới được qua API: panel Bước 7 truyền đúng 1 implant, ca 1 implant đảo trục bị chặn. Hướng sửa: kiểm từng trục.

### P2-2: panel không vô hiệu hóa khi sửa node thủ công
Đo trong Slicer 5.8.1 với `GuideExportPanel` thật:
- Kéo điểm **đường viền máng** (ClosedCurve): `GetMTime()` không đổi, khóa `_export_key` không đổi, `refresh()` vẫn giữ kết quả cũ.
- Kéo điểm **trục implant thủ công** (Line): khóa đổi, nhưng không có observer nên trạng thái cũ còn trên màn hình tới khi có thao tác khác gọi `refresh()`.

Ảnh hưởng: chỉ là thông báo/kết quả hiển thị cũ. Lần xuất hoặc xem thử sau đọc lại node và đo lại; không có đường nào ghi STL từ kết quả cũ. Câu "xóa kết quả khi đổi thông số" trong `V2-04_DONE.md` chưa đúng cho đường viền. Hướng sửa: đưa tọa độ control point vào khóa và gắn observer `PointModifiedEvent`.

## Đã thử, không phá được

| Phép thử | Kết quả |
|---|---|
| Mặt/cạnh/đỉnh tiếp tuyến vành đáy, đỉnh, lip; pose ngẫu nhiên ±450 mm; 0 / −1e−6 / +1e−6 | CONTACT / COLLISION / CLEAR đúng; cận dưới ≤ khoảng hở thật |
| 160 tứ diện (pytest) + 1500 tứ diện (ngoài pytest) so chuẩn lồi độc lập (lưới + SLSQP) | 0 CLEAR giả, 0 UNKNOWN |
| NaN, sửa list sleeve sau `prepare_only`, `KeyboardInterrupt` ở lần đo cuối | Chặn, không có thư mục xuất |
| Ngưỡng 299/300/301 và 699/700/701, góc phương vị và thứ tự ngẫu nhiên, hai hàm | Chỉ cảnh báo upper < 0,3, lower > 0,7 |
| Nhãn `None`, `""`, `auto`, `unknown`, `both`, số | UNKNOWN; panel chặn, không mặc định `upper` |

Test sẵn có của V2-04 phủ thêm lưới hở/suy biến/đảo mặt/thiếu, cờ cảnh báo tắt, đổi kit và pose; đều pass.

### Ca thật (PythonSlicer UTF-8)
`run_guide_from_pose`, spacing 0,23; chuẩn đối chiếu là bộ tối ưu lồi riêng của audit trên lưới thật.

| | real_lower | real_upper |
|---|---|---|
| Pose chuẩn: khoảng hở báo / chuẩn / cận dưới (mm) | 0,500000 / 0,500000 / 0,430713 | 0,500000 / 0,500000 / 0,440619 |
| STL | kín, 1 mảnh, 0 tự cắt, 38 496 mặt, dày 2,638 | kín, 1 mảnh, 0 tự cắt, 49 036 mặt, dày 2,622 |
| Hạ sleeve tới còn +1e−6 / −1e−6 mm | CLEAR / COLLISION | CLEAR / COLLISION |
| Chạm (chuẩn 1,9e−9 mm) → pipeline | bị cổng thân máng chặn (khe 0,2), không xuất | như bên |
| Xuyên 0,25 mm → pipeline | COLLISION −0,248456, không xuất | COLLISION −0,25, không xuất |
| Sai hàm / thiếu / `unknown` / đảo trục | chặn cả 4, không xuất | chặn cả 4, không xuất |

Slicer Qt/MRML: `scripts/slicer_e2e_real_chain.py` PASS cả 2 ca (Bước 4 → 9, STL 14 556 / 17 868 mặt). Chuỗi riêng Bước 4 → 7: ghép IOS, kéo implant, xem thử 0,38, từ chối trường sai, xuất 0,23; sửa đường kính ngoài và kéo pose đều xóa kết quả, trạng thái và bản xem thử; không bước nào `approved`.

`scripts/slicer_l5_widgets_check.py` FAIL ở bước đo M2-04 (nhãn khoảng cách và nút lấy mẫu đã đổi từ A11-33), trước khi tới máng. Script cũ, không thuộc V2-04, nên sửa trong WP khác.

### `test_guide_pipeline_real.py` (dòng 24 `V2-04_DONE.md`)
Chạy trên `git archive fefbab5` và trên HEAD: cùng 7/8, cùng lỗi `vòng vá tự cắt khi chiếu` (`ivn/ios_close.py:325`) tại `test_real_backend_ab_identical_results_and_faster`. **Có sẵn từ gốc, không phải regression.** Cùng file, đường bench cũ ghi `BLOCKED_FAIL_CLOSED` cho cả 2 ca ở cả hai commit (lower: vá tự cắt; upper: thân mỏng 0,0043 mm), nên test "xuất hoặc chặn có lý do" pass mà không xuất STL nào.

## Ghi nhận nhỏ (không chặn)
- Đường thủ công trên panel không truyền `teeth_points_lps`: chỉ có phép bỏ phiếu z > 0,1, không có PCA.
- Cảnh báo hàm là chặn cứng, không có nút bác sĩ xác nhận để đi tiếp (BSR hỏi rồi cho chọn). Implant nghiêng gần ngang ở hàm trên sẽ không xuất được. Owner quyết.
- Độ xuyên báo ra là cận trên theo điểm mẫu: real_lower −0,2485 so với chuẩn −0,25. Vẫn chặn.
- Cổng sleeve chấp nhận mọi khoảng hở dương; khe tối thiểu thực tế do cổng thân máng 0,2 mm giữ.

## Đối chiếu nguồn
- `BlueSkyPlan.exe` giải nén từ `01_Original_Archive-004.7z`, SHA-256 `7427c840…f59a2a` khớp. Hằng PE: `14279f450`=0,3, `f578`=0,7, `f388`=0,1, `f0f8`=0,3f, `f1d8`=0,7f, `f160`=0,5f.
- `functions.sqlite`: `140275540` chỉ hỏi khi (upper và < 0,3) hoặc (lower và > 0,7); `140269860` dùng mô hình khi tỷ phần trong [0,3; 0,7]. V2-04 khớp.
- `K3_guide_dossier.md`, `K8_segmentation_dossier.md`: không thấy nêu các địa chỉ này. `140b2b240/140b2f340`: pseudocode không có chuỗi hay hằng đọc được, audit không dựng lại công thức từ đó.
- OSS `Dental-CBCT-Viewer/src/core/guideValidate.ts` (kiểm đường khoan với giải phẫu trước CSG, không kiểm sleeve với mô hình) và `implantGeometry.ts` (trục platform → chóp). V2-04 chặt hơn OSS ở mục này.

## Lệnh đã chạy
- `.venv`, `pytest -q -n 2 --dist loadfile`: nhóm guide (guide, body, hug, pipeline, pipeline_real, window, export_step, window_step, v2_04) **180 passed, 2 skipped**; nhóm audit_v204, v2_04, v2_03, audit_v203, a1121_22, a1127_28, u1_u4, real_chain_e2e **210 passed, 2 xfailed**. Hai nhóm trùng `v2_04`. Không chạy full suite.
- `check_portability.py`: 0 vi phạm.
