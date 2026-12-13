# AUDIT-33 · Thanh tra độc lập A11-33 (`6360a31`), 13/12/2026

Người soi: Claude (`claude-sonnet-5-5`), khác hãng với người viết (Codex2). Chỉ soi `git show 6360a31`.
Không sửa code sản phẩm. Probe: `tests/test_audit_a1133.py`.

## Kết luận: PASS WITH FINDINGS

Các phép tính và cổng fail-closed đứng vững trước probe. Không thấy lỗi làm ra số "an toàn" sai.
Trước khi coi A11-33 là xong, Lead cần quyết M1 (chưa nối luồng chạy) và M2 (đổi hành vi nâng xoang).

| Mảng | Kết luận |
|---|---|
| Bone quality + panel Bước 5 | PASS |
| RidgeProbe / socket audit | PASS phần lõi; M1, A1 |
| Nâng xoang | PASS phần RBH UNKNOWN; M2 |
| Loader FSP + so sánh A12 | PASS phần lõi; M1, M3, A2, A3 |

## Phát hiện

- **M1 (lớn). Ba phần mới không có nơi gọi trên luồng chạy.** `RidgeProbe`, `RidgeLiftPlanSpec`, `load_fsp_catalog`, `compare_catalog_rankings` chỉ xuất hiện trong chính module của chúng và test. Chỉ phần GV ở Bước 5 tới được người dùng.
  - `ui/sinus_panel.py` dựng `SinusLiftPlanSpec` thường. `logic/sinus_step.py` thay `site_lps` bằng platform implant, mà `RidgeProbe` đòi điểm nằm ngoài xương phía thân răng. Truyền `RidgeLiftPlanSpec` qua đường này sẽ bị từ chối khi platform nằm ngang hoặc dưới mào (đọc code; probe gọi thẳng `simulate_sinus_lift` với điểm trong xương).
  - `SinusStepResult.display_lines` không hiện `lift.note`, nên câu "Chưa khảo sát vỏ mào và ổ nhổ răng" không tới bác sĩ.
  - Trái `CLAUDE.md` mục 2 (chuyển giao vào luồng chính). Tracker ghi `ported_to` cho `BSR-SINUS-GRAFT` và `OSS-SLICER-FSP` rộng hơn thực tế.
  - Đề xuất: mở WP nối UI (điểm khảo sát riêng phía thân răng, nguồn hai mốc GV), ghi vào `PARITY_BACKLOG.md`.
- **M2 (vừa). Nâng xoang với mask xoang chạm FOV nay bị từ chối hẳn.** Cùng phantom, cùng điểm: `9bb1c9e` trả 12,445 mm³, `rbh_status=UNKNOWN`, số hiển thị 4,80 mm; `6360a31` ném `SinusLiftError: sinus label touches the scan boundary`.
  - Áp dụng cả cho đường cũ không có ridge. DONE ghi "Thiếu tham số thì đường cũ chỉ đo hình học", không nêu thay đổi này.
  - Chuỗi tiếng Anh đi thẳng ra UI ("Mô phỏng nâng xoang UNKNOWN • sinus label…").
  - Vẫn fail closed. Lead quyết giữ (sửa thông báo) hay trả lại thể tích ESTIMATED. CBCT hàm trên thường cắt xoang.
- **M3 (nhỏ).** Số nguyên JSON cực lớn trong catalog FSP làm `math.isfinite` ném `OverflowError` thay vì `CatalogError` (xfail).

### Advisory

- **A1.** Kết quả `RidgeProbe` phụ thuộc hoàn toàn vào hai mốc GV do bên gọi cấp; ứng dụng chưa có nguồn mốc. Trên hai ca thật, với mốc thử (khí = phân vị 1, xốp = trung vị mask xương), độ phủ vỏ mào = 0,0 ở mọi vị trí đo được, tức luôn cờ. Đây là mốc thử, không kết luận được về giải phẫu; khi nối UI cần cách chọn mốc và đo tỷ lệ báo động giả.
- **A2.** `compare_catalog_rankings`: cỡ D, L trùng nhau giữa hai hệ thì BSR theo thứ tự đầu vào, max-score theo `ref`, nên `same_first=False` dù chỉ hòa. Max-score từ chối thì mất luôn kết quả BSR. Biên dung sai không có epsilon (4,4 với đích 4, tol 0,1 bị loại; có từ K24).
- **A3.** Loader không thể tự chặn dữ liệu hãng độc quyền: `Mis-7.json` thượng nguồn (Brand "Dentsply Sirona") nạp được với chuỗi giấy phép bất kỳ khác rỗng. Quyền dùng là lời khai của bên gọi. Commit không kèm dữ liệu hãng.
- **A4.** Script benchmark và script Slicer cho Bước 5 của A11-33 không được commit. Tái lập được 234 cặp, 233 trùng, cặp sai số khác biệt khớp DONE. Thời gian 73/15 ms không đo lại.
- **A5.** Loader từ chối `Offset = 0` trong khi GUI thượng nguồn cho phép 0. Không thấy file thượng nguồn nào dùng 0.

## Đã kiểm và đạt

- GV: không ghi vào F06, nhãn không có HU/Misch; biểu mẫu định tính giữ nguyên. Lấy mẫu trên lưới dị hướng xoay (6 hướng) khớp voxel gần nhất tính độc lập; gain/offset đi thẳng; thiếu một mẫu vòng (FOV hoặc NaN) thì từ chối cả hồ sơ.
- Cắt ROI của `RidgeProbe` cho kết quả giống hệt audit trên toàn lưới (8 lưới xiên). Thiếu, đảo hoặc không hữu hạn mốc GV thì từ chối.
- Thiếu vỏ hoặc lõm tâm: `rbh_status=UNKNOWN`, cận dưới `None`, số hiển thị còn lại có nhãn (đọc code + test của A11-33).
- FSP: đơn vị, loại linh kiện, mốc Offset mâu thuẫn bị từ chối; thiếu `kind`/`platform` không tạo được `CatalogItem`; pin không xếp hạng được; schema ba file thượng nguồn nạp đúng.
- Đối chiếu nguồn: tỷ lệ 1,35 khớp `ridge.py`; vòng 60% bán kính khớp `boneQuality.ts` (không port trilinear và lớp Misch); đường kính pin/vòng khớp `GenericImplCreator.py` và ba file JSON; BSR R-C §B ghi voxel gần nhất (`R_C_seg_bone_L3.md:54`, ngoài biên trả -1000, ImplantVN từ chối); ba địa chỉ `0x140ee9b30`, `0x140ee7d50`, `0x140952d80` có trong `functions.sqlite`; giấy phép MIT của hai repo khớp `THIRD_PARTY.md`.
- Chưa đọc lại: `01_Original_Archive-004.7z`, nội dung `wizard.xml`.

## Đã chạy (macOS)

- `tests/test_a1133_bone_graft_catalog.py`: 17 passed.
- Nhóm bone/graft/sinus/catalog/reslice + probe trên nhánh: 351 passed, 3 xfailed.
- Cùng nhóm trên cây gộp `main` `376c827` + `6360a31` (`merge-tree` không xung đột) + probe: 351 passed, 3 xfailed.
- Toàn bộ `tests slicer/ImplantVN/tests` trên nhánh audit: 3386 passed, 41 skipped, 6 xfailed (22 phút 38 giây, `-n 4`), gồm probe mới.
- Slicer 5.8.1, `LANG=en_US.UTF-8`, `scripts/slicer_e2e_real_chain.py`: `real_lower` PASS (STL 14132 mặt, PDF 23895 byte), `real_upper` PASS (STL 17892 mặt, PDF 23654 byte).
- Probe Slicer tạm (không commit), kéo pose Bước 7 rồi Bước 5, cả hai ca PASS: trước khi kéo có thông báo đặt trục; hồ sơ 11 độ sâu; GV một điểm bằng đúng voxel; điểm ngoài volume bị từ chối; `RidgeProbe` tại platform bị từ chối (điểm không nằm ngoài xương), lùi 4 và 8 mm chạy được.
- Chưa chạy Windows, chưa nghiệm thu lâm sàng.
