# Backlog triển khai theo Feature Parity (cập nhật 14/12/2026)

Mốc gốc 10/12 lấy từ FULL FEATURE PARITY AUDIT (Gemini, `main @ 72c3e11`). Ma trận gốc có tham chiếu BSR được lưu ngoài repo. A11-23 chấm tại `53f797c`. A11-25 rà lại tại `8abe0af` với cùng **N = 35** tính năng Implant. [Ma trận 12/12](audit/IMPLANTVN_PARITY_MATRIX_2026-12-12.csv) · [Báo cáo 12/12](audit/FEATURE_PARITY_UPDATE_2026-12-12.md) · [Audit A11-25](audit/AUDIT_A11_21_22_23.md)

**14/12 · V2-17** rà lại cùng 35 ID tại commit `031033d` trên `main` (cây `c83a7536`). [Ma trận 14/12](audit/IMPLANTVN_PARITY_MATRIX_2026-12-14.csv) · [Bằng chứng và giới hạn theo WP](audit/FEATURE_PARITY_UPDATE_2026-12-14.md) · [Tracker BSR và OSS](research/BSR_OSS_EXHAUSTION_TRACKER.json)

| Mức tích lũy | 10/12 · `72c3e11` | 12/12 · `53f797c` | 12/12 · `8abe0af` | 14/12 · `031033d` |
|---|---:|---:|---:|---:|
| L0+ | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L1+ | 30/35 (85,7%) | 33/35 (94,3%) | 33/35 (94,3%) | 33/35 (94,3%) |
| L2+ | 30/35 (85,7%) | 33/35 (94,3%) | 33/35 (94,3%) | 33/35 (94,3%) |
| L3+ | 28/35 (80,0%) | 33/35 (94,3%) | 33/35 (94,3%) | 33/35 (94,3%) |
| L4+ | 15/35 (42,9%) | 30/35 (85,7%) | 30/35 (85,7%) | 30/35 (85,7%) |
| L5+ | 6/35 (17,1%) | 8/35 (22,9%) | 9/35 (25,7%) | 15/35 (42,9%) |
| L6+ | 3/35 (8,6%) | 4/35 (11,4%) | 4/35 (11,4%) | 8/35 (22,9%) |
| L7 | 0/35 (0,0%) | 0/35 (0,0%) | 0/35 (0,0%) | 0/35 (0,0%) |

Tại `8abe0af`, số ID ở **đúng từng mức** từ L0 đến L7 lần lượt là **2, 0, 0, 3, 21, 5, 4, 0**. Chỉ BSP-M7-04 tăng một mức so với `53f797c`.

Tại `031033d`, số ID **đúng từng mức** L0 đến L7 là **2, 0, 0, 3, 15, 7, 8, 0**. So với `8abe0af`, 7 ID tăng và 28 ID giữ nguyên. Kiểm chéo PASS của 13 WP áp dụng cho 60 mục triển khai hoặc đối chứng nhóm A. R31-01, R31-02 và R31-03 vẫn OPEN ở nguồn. Chưa có nghiệm thu Windows hay lâm sàng.

## Bằng chứng và ưu tiên ngày 14/12

- [A11-24](../outputs/agent_mailbox/to_claude/A11-24_DONE.md) và [V2-UX](audit/AUDIT_V2UX.md) bổ sung thao tác thật ở Bước 4, 5, 6 và 7. V2-17 chạy lại [kiểm tra widget](../scripts/slicer_l5_widgets_check.py) trên Slicer 5.8.1 với hai bundle cục bộ. Bốn trang demo giảm từ 7 xuống 6 lần bấm trong phép so của V2-UX. Chế độ kiểm định vẫn chặn S2 trước khi duyệt S1.
- [A11-27/28](audit/AUDIT_A11_27_28.md) và [A11-29](audit/AUDIT_A11_29.md) đã xử lý U1–U4 và G1–G3 của mốc cũ. [V2-UX](audit/AUDIT_V2UX.md) đóng P2-2 của V2-04. Vẫn cần xử lý [trục đảo khi nhiều implant](audit/AUDIT_V204.md) và [chạm đáy rãnh](audit/AUDIT_V202R2.md).
- Ưu tiên kiểm vẽ cung, hướng lắp, contour và cửa sổ qua widget, kiểm vị trí đích VNS và đo lại với cùi mài có mốc. Cần tách đường thử nghiệm Hugger, cữ khoan và ghép cổ mão khỏi số liệu đường mặc định khi chấm. Tất cả đầu ra demo vẫn là bản nháp nghiên cứu.

## Lịch sử tại 12/12 · A11-25

- [K29](knowledge/K29_guide_speed.md) và [A11-21](../outputs/agent_mailbox/to_claude/A11-21_DONE.md) đo xuất máng nghiên cứu 0,23 mm trong PythonSlicer với cùng pose mô phỏng. Hàm dưới giảm từ 137,9 xuống **32,7 s**, hàm trên từ 52,4 xuống **21,8 s**. Mốc GUI K28 dùng điều kiện khác.
- [Runner A11-22](../scripts/slicer_e2e_real_chain.py) đi 4→7→6→7→9 qua ghép IOS, thay pose, tạo mão trên Ti-base, xem trước máng 0,38 mm và xuất PDF nháp. Theo kết quả được cung cấp cho A11-25, `real_lower` PASS với STL 14132 mặt và PDF 23824 byte, `real_upper` PASS với STL 17892 mặt và PDF 23658 byte. Cổng xuất PDF chính thức vẫn đóng.
- Tại mốc 12/12, ưu tiên sửa quét nắp và đo lại thành mỏng (G1–G3), đồng bộ pose khi kéo/Undo, xóa kết quả cũ và ghi nhãn nháp trước khi công bố file (U1–U4). [Probe synthetic](../tests/test_audit_a1121_22.py) ghi nhận bảy phản ví dụ. Mức L mô tả bằng chứng thực thi, chưa xác nhận an toàn.

## Quy tắc nâng L-level (chỉ nâng khi có bằng chứng)

| Lên mức | Bằng chứng bắt buộc ghi vào ma trận |
|---|---|
| L3 | Commit + unit/analytic test (synthetic) |
| L4 | Commit + chỗ nối pipeline (`file:hàm` được gọi mặc định trong `ivn.geom.pipeline` / `ivn.planner` / E2E) + test E2E |
| L5 | L4 + script Slicer thật bấm qua widget (headless `LANG=C`), PASS. Tính năng phải thao tác được, không chỉ xem. |
| L6 | L5 + chạy trên 2 ca thật ẩn danh (BlueSky lower/upper, `IVN_EXTERNAL_SAMPLES_DIR`), có số liệu kết quả |
| L7 | L6 + kiểm định với bác sĩ và benchmark đối chứng trên ca thật. Không tự nâng. |

- Sau mỗi đợt merge, Lead cập nhật CSV (các cột `ivn_commits_and_tests`, `wired_in_pipeline`, `has_slicer_ui`, `tested_on_real_data`, `maturity_level`) và ghi một dòng vào mục "Nhật ký thay đổi parity" bên dưới.
- Gemini audit lại chéo theo định kỳ.
- Không nâng mức khi thiếu bất kỳ lớp bằng chứng nào.
- Các safety gate (fail-closed, K11 phương án A, không ngưỡng lâm sàng mặc định) giữ nguyên ở mọi WP.

## Backlog (WP → Feature ID)

Ký hiệu cột Người làm:
- **Dev**: Sonnet Dev (UI Slicer + nối dây).
- **Codex**: csa codex2 (viết test/nối thuật toán, tối ưu hiệu năng; giao dạng review/test, không dạng red-team).
- **Gemini**: csa gpro (audit parity, nghiên cứu BSR/OSS).
- **Pro**: csa claude pro (review chéo).
- **Free**: Free Pool deepseek-v4.1-flash-free. Chỉ nhận việc synthetic/OSS, không nhận thuật toán an toàn, không nhận dữ liệu BSR hay dữ liệu bệnh nhân.
- **Lead**: nghiệm thu mọi WP.

### Đợt 1: đường găng ca thật và bộ CAD thủ công cho bác sĩ

Các mức trong bảng WP là mục tiêu theo kế hoạch 10/12. Mức đã xác minh ngày 14/12 được ghi theo từng ID trong ma trận và nhật ký.

| WP | Feature ID | Mức hiện tại → mục tiêu | Nội dung | Người làm |
|---|---|---|---|---|
| A9-21 | BSP-M3-03, BSP-M4-02, BSP-M9-01 | L3/L4/L5 → L6 | DentalSegmentator trên 2 ca thật, khớp IOS↔CBCT, chạy Bước 1–9 trên ca thật, giữ gate | Dev |
| A10-01 | BSP-M5-02, BSP-M5-04 | L4 → L5 (L6 trên ca thật) | Kéo/xoay implant trên MPR + 3D (gizmo), đổi đường kính/chiều dài, kiểm an toàn chạy lại tức thì | Dev |
| A10-02 | BSP-M2-03, BSP-M5-02 | L5 → L6 | Lát cắt theo trục implant (dọc/ngang trục) bám theo implant khi kéo | Dev |
| A10-03 | BSP-M3-04 | L3 → L5 | Vẽ/sửa ống thần kinh: chấm chuỗi điểm trên lát cắt → `ivn/canal.py`, sửa điểm, bán kính | Dev |
| A10-04 | BSP-M2-04 | L2 → L5 | Đo xương thủ công: thước khoảng cách/góc trên MPR, đo HU tại điểm (vẫn là UNKNOWN nếu chưa hiệu chuẩn), form chất lượng xương Bước 5 | Dev |
| A10-05 | BSP-M4-02, BSP-M4-04 | L4/L0 → L5 | Registration bằng landmark (≥3 cặp điểm CBCT–IOS) → `ivn/reg.py` + ICP; chỉnh tay transform (tịnh tiến/xoay), QC TRE/RMS giữ gate | Dev |
| A10-06 | BSP-M6-02, BSP-M6-01, BSP-M6-03, BSP-M6-04 | L0/L3 → L5 | Vẽ đường viền máng trên lưới hàm; cắt ROI + đóng lưới IOS hở; nối `insertion.py` → `guide_body.py` → `guide_hug.py` | Dev (UI) + Codex (đóng lưới, test) |
| A10-07 | BSP-M6-03, BSP-M6-05, BSP-M8-01 | L3/L6 → L5 | Thiết kế sleeve (đường kính, offset, chiều cao), trình tự mũi khoan/drill stop, xuất STL máng (nhãn RESEARCH ONLY) | Dev + Codex |
| A10-08 | BSP-M3-05 | L3 → L5 | ROI xoang bằng điểm hạt giống → `ivn/sinus.py`; RBH vẫn UNKNOWN nếu chưa chứng nhận (K11 phương án A) | Dev |
| A10-09 | BSP-M1-02 | L4 → L5 | Save/Open phiên ca + Undo/Redo cho thao tác CAD | Dev |

### Đợt 2: nối 13 nhóm đang ở L3 vào pipeline (L3 → L4)

| WP | Feature ID | Nội dung | Người làm |
|---|---|---|---|
| A11-01 | BSP-M3-01 | `fdi_assign.py` nối vào `seg_runner`/`pano_step` (kết quả là gợi ý, bác sĩ xác nhận) | Codex |
| A11-02 | BSP-M4-01 | `reg_init_triplet.py` làm khởi tạo cho A10-05 (không auto-pass) | Codex |
| A11-03 | BSP-M6-01/03/04/05 | E2E guide chain mặc định trong pipeline (đi cùng A10-06/07) | Codex |
| A11-04 | BSP-M7-02, BSP-M7-03 | `margin_line.py`, `crown_bottom.py` vào pipeline phục hình | Codex |
| A11-05 | BSP-M8-02 | `mesh_ops`/`mesh_offset`/`mesh_decimate` vào pipeline xuất mesh | Codex |
| A11-06 | BSP-M9-03 | `nav_export.py` vào bước xuất | Codex |
| (A9-21, A10-03, A10-08) | BSP-M3-03/04/05 | đã nằm ở Đợt 1 | Dev |

### Đợt 3: hoàn thiện UI cho 9 nhóm đang ở L4 (L4 → L5)

| WP | Feature ID | Nội dung | Người làm |
|---|---|---|---|
| (A10-01) | BSP-M5-02, BSP-M5-04 | xem Đợt 1 | Dev |
| (A10-05) | BSP-M4-02 | xem Đợt 1 | Dev |
| (A10-09) | BSP-M1-02 | xem Đợt 1 | Dev |
| A12-01 | BSP-M5-01 | Chọn hãng/dòng implant/kit khoan trong UI từ `config/catalogs` (nguồn có giấy phép; không bịa số) | Dev |
| A12-02 | BSP-M5-03 | Nút "gợi ý đặt implant" từ vị trí răng mất (K6/K15/K24); kết quả là gợi ý AI, cần bác sĩ duyệt | Dev + Codex |
| A12-03 | BSP-M5-05 | Vẽ vùng ghép xương/nâng xoang, nối `sinus_lift.py` | Dev |
| A12-04 | BSP-M4-05 | Chọn hàm đối kháng, bite registration trong UI | Dev |
| A12-05 | BSP-M7-01 | Răng ảo: gizmo xoay/scale mão, thư viện hình thái (nguồn mở có giấy phép) | Dev |

### Song song: Integrated R&D (BSR + OSS), không dừng

| WP | Feature ID | Nội dung | Người làm |
|---|---|---|---|
| R-01 | BSP-M6-03, BSP-M6-01, BSP-M8-02 | Tăng tốc hình học trên lưới thật 100k–300k mặt (BVH/VTK/Numba): guide_body, insertion, decimate | Codex |
| R-02 | BSP-M6-03 | BSR K18: nguồn thickness/khe g, undercut weight, `narrowCurved`, cửa sổ kiểm tra (dossier L3, không chép mã) | Gemini → Lead |
| R-03 | BSP-M7-04, BSP-M7-05 | Ti-base/lỗ vít, CSG cut/merge mão (BSR R-G/R-G2 + OSS manifold/CGAL) | Gemini |
| R-04 | BSP-M2-01 | DICOM nén JPEG2000/RLE (GDCM/pylibjpeg-openjpeg), test với Slicer | Free (khảo sát OSS) → Codex |
| R-05 | BSP-M3-02 | Phân đoạn từng răng on-click: khảo sát OSS (giấy phép, CPU Mac) | Free |
| R-06 | BSP-M4-03 | Points-to-Volume 6-DOF: xác định có cần không khi đã có landmark + ICP | Gemini |

## Nhật ký thay đổi parity

| Ngày | WP / commit | Feature | Mức cũ → mới | Bằng chứng (commit · wiring · UI runtime · real-data) |
|---|---|---|---|---|
| 10/12 | baseline `72c3e11` | — | — | Gemini audit |
| 12/12 | A10-05/06, A11-06 | BSP-M4-04, BSP-M6-02, BSP-M7-04 | L0 → L4 | Đường chỉnh registration, biên máng và Ti-base có điểm gọi và kiểm tích hợp. Probe MRML hoặc offline. |
| 12/12 | A10-04 | BSP-M2-04 | L2 → L4 | Đo đạc nối Bước 5, có probe số giải tích. |
| 12/12 | A11-19 | BSP-M7-05 | L2 → L3 | Audit tiếp xúc và xuyên thấu có test giải tích. Còn thiếu giải va chạm và cắt/gộp cầu. |
| 12/12 | A9-21, A10-03/06/08, A11-01/04/05/07/08/10/16/18/20 | BSP-M3-01/03/04/05, BSP-M4-01, BSP-M6-01/03, BSP-M7-02/03, BSP-M8-02 | L3 → L4 | Đã xác minh điểm gọi và chuỗi kiểm tích hợp. Ghép tự động và undercut có số ở hai mẫu. A11-20 xuất thân+sleeve cả hai mẫu, chưa có cửa sổ hoặc script click-through tổ hợp. |
| 12/12 | P-02, A11-12 | BSP-M9-03 | L3 → L5 | Click-through nút XNav nghiên cứu ở Bước 9 PASS trên phantom R46/R16. |
| 12/12 | A10-01/09, A11-09 | BSP-M1-02, BSP-M5-04 | L4 → L5 | Script kiểm Lưu/Mở, Undo/Redo và đo lại an toàn trên phantom. |
| 12/12 | A10-01, A11-17 | BSP-M5-02 | L4 → L6 | Kéo implant qua 3D/Red trên cả hai mẫu ở chế độ Trải nghiệm, có kiểm đồng bộ MPR và ô số. |
| 12/12 | A10-02, A11-17, A11-23 | BSP-M2-02, BSP-M2-03 | L5 → L4 | Rà lại phạm vi L5. Còn thiếu click-through bộ điều khiển reslice theo implant và thao tác dựng/sửa cung Pano/CPR. |
| 12/12 | A11-21 `92156fa` | BSP-M6-03, BSP-M8-02 | L4 → L4 | Tăng tốc xuất và chuẩn bị lưới. Còn thiếu cửa sổ và luồng xử lý mesh tổng quát. |
| 12/12 | A11-22 `98d04ac`, A11-25 | BSP-M7-04 | L4 → L5 | Bấm tạo mão trên Ti-base, kiểm kín, trục và node. Chưa có số đo kênh vít riêng trên hai mẫu. |
| 12/12 | A11-22 `98d04ac`, A11-25 | BSP-M4-01, BSP-M6-01/02/03, BSP-M7-01 | L4 → L4 | Nút ghép có điều kiện. Hướng lắp, contour và mão sinh tự động. Preview chưa kiểm cửa sổ. |
| 12/12 | A11-22 `98d04ac`, A11-25 | BSP-M1-01, BSP-M5-02, BSP-M8-01, BSP-M9-01 | L6, L6, L6, L5 giữ nguyên | Hai lượt qua widget Trải nghiệm có STL và PDF nháp. Chưa xuất PDF phẫu thuật qua chuỗi duyệt. |
| 14/12 | A11-24 `2e66fbb`, V2-06, V2-UX-PREP và V2-UX | BSP-M2-02, BSP-M2-04, BSP-M4-01 | L4 → L6 | Ba lát bám +30° và 4 mm, 11 độ sâu GV trên mỗi mẫu, bấm ghép lại với RMS bề mặt 0,375316 / 0,386969 mm. Chưa có hiệu chuẩn hoặc TRE độc lập. |
| 14/12 | V2-10 `f98bdeb` | BSP-M5-03 | L4 → L5 | Bấm VNS và hủy khi kéo. Hai khe tự nhiên không có seed đo được. Chỉ xem thử trên cột đủ xương. |
| 14/12 | A11-24, V2-07, V2-UX | BSP-M7-02, BSP-M7-03 | L4 → L5 | Nút tạo viền và đáy đạt trên trụ tổng hợp. IOS thiếu mốc bị chặn. ROI từ mask chưa thay được cùi mài. |
| 14/12 | A11-24, V2-UX `c45fb60` | BSP-M7-04 | L5 → L6 | Cắt riêng kênh vít trên Ti-base minh họa, đo 11,095 / 14,582 mm³. |
| 14/12 | V2-03/04/08, V2-UX | BSP-M6-03, BSP-M9-01 | L4, L5 giữ nguyên | Thân và sleeve 0,23 mm đạt, metadata hai STL đều ghi 0 cửa sổ. PDF nháp chưa kiểm nội dung phẫu thuật và trình tự khoan. |
| 14/12 | V2-02/03/08 | BSP-M6-04, BSP-M6-05, BSP-M7-05 | L3 giữ nguyên | Hugger và sửa va chạm cần truyền riêng, drill_stop bị chặn. Thiếu E2E mặc định. |
