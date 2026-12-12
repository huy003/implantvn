# R-11 · Vét `BlueSkyPlan.exe` và kho tài nguyên gốc (phần 1)

Ngày 13/12/2026 · nhánh `team/R-11` · phân tích tĩnh (pseudocode trong `functions.sqlite`, hằng số đọc từ `.rdata/.data`). Không chạy BSR, không chạy ImplantVN trên ca thật, không sửa code. Địa chỉ là VA của `BlueSkyPlan.exe_7427C8405226`.

## 0. Giới hạn phải đọc trước

- Cả hai shard đã rời trạng thái `chưa khảo sát`, nhưng **phần lớn mới ở mức L1 lập bản đồ tự động**: VA, vtable, bases, kích thước, caller/callee, chuỗi và hằng số do script trích. Ghi chú của các mục này mở đầu bằng `[L1] auto-profile (chua doc tay)`.
- **Yêu cầu "đọc và kiểm chứng 100%" chưa đạt ở mức pseudocode.** Chỉ vài chục hàm/lớp được đọc tay (L2/L3). Script xếp hạng đã đưa khoảng 300 mục điểm cao nhất của mỗi shard ra bản tóm tắt để lọc; tóm tắt không phải là đọc pseudocode.
- Không mục nào đạt L4 (không có probe tái lập).

## 1. Số liệu sau `coverage.py mark-batch` (batch 10.324 mục, `OK`)

| Tập | Tổng | L3 (`đã phân tích`) | L2 đọc tay | L1 auto-profile | L0 RTTI | Còn `chưa khảo sát` |
|---|---:|---:|---:|---:|---:|---:|
| `R-11_BlueSkyPlan.jsonl` | 4.743 | 8 | 6 | 4.724 | 5 | 0 |
| `R-11_hidden_FUN.jsonl` | 5.577 | 5 | 12 | 5.560 | 0 | 0 |

4 mục ngoài shard cũng được ghi. Các hàm mà WP khác đã phân tích hoặc khảo sát sâu hơn được giữ nguyên, không ghi đè (trừ `1405e59a0`, `1405eaaf0` được nâng mức). Toàn module còn 9 mục `chưa khảo sát` ngoài hai shard này (nhóm chỉnh nha/bracket).

## 2. Đặt implant tự động tất định (L3)

`docs/knowledge/K6.md` đã nêu luồng ở mức "TB". R-11 bổ sung hằng số.

**Điều phối `0x141438510`** (gọi từ `0x141439880`): `BoneLimitsDetection` → lặp `ImplantPositionDetection` → `ImplantInclination` → tùy cờ `+0x2e0` thì `GridSearch` + `InclinationObjectiveFunction` → dịch cuối theo trục. Trong vòng lặp, độ sâu d đi từ 1,5 đến 2,5 mm, bước 0,1 (dấu theo hàm); hướng ngang là `(a_y, −a_x, a_z)`; nhận khi cả hai khoảng cách thỏa `0,5 ≤ |d_i| < 10` mm; độ dịch là `Σ(d1+d2)/(2n)`, tức căn implant vào giữa sống hàm theo chiều ngoài–trong.

**`BoneLimitsDetectionOperator` `0x141453bf0`**: cửa sổ z 7 mm theo hàm; cộng HU trên các vòng tròn (offset kiểu midpoint-circle, `0x141452f50`) bán kính 4→12 mm, bước bằng voxel; `0x1414532a0` tìm cạnh với ngưỡng `min + f·(max−min)`, f từ 0,1 bước 0,05, gộp khe có dây cung ≤ 5 mm, đòi đúng 4 chuyển tiếp; điểm bán kính `1/(|(p3−p2)+(p1−p0)−π|+1)`; sau đó chọn tứ giác có `|chéo1+chéo2−cạnh−cạnh|` nhỏ nhất.

**`ImplantPositionDetectionOperator` `0x141458510`**: bắn hai tia ngược chiều vào lưới xương (`0x1414686f0`), trả khoảng cách có dấu.

**`InclinationObjectiveFunction` `0x14145ca80`**: hướng `normalize(tan a0, tan a1, ±1)`; mỗi bước lấy trung bình đĩa Gauss `exp(−0,1·r²)`, `r² ≤ 4` (đơn vị voxel); bắt đầu ghi sau giá trị trung bình ≥ 1 đầu tiên, cửa sổ 10 mm; chia 100. Làm trơn `0x14145d160` là Nadaraya–Watson với trọng số `exp(−|Δx|)`. Chi phí = `|hệ số góc hồi quy| + 0,5·Σ(các bước giảm)`. Thứ tự "tìm xương rồi mới mở cửa sổ" suy từ pseudocode, chưa đối chiếu assembly.

**`GridSearch` `0x14145c4e0`/`0x14145b9c0`**: hộp ±0,5 cho hai góc, tham số 10000 / 0,1 (co bước) / 100 (số ứng viên giữ), song song OpenMP.

`ImplantInclinationOperator` `0x141458230` mới đọc L2 (hai góc từ profile HU, `0x141455f30`, `0x141457300`, cửa sổ ±15 mm).

**Đối chiếu.** `ivn/planner.py` sinh lưới ứng viên theo đầu vào tường minh, `ivn/plan_refine.py` tinh chỉnh bằng pattern search (K6.md). Trong `ivn/` tôi không thấy bước suy trục khởi đầu từ profile HU hay tự căn giữa sống hàm. OSS `dentistry-implant-planner/dentistry/ridge.py` **đo** chiều cao và bề rộng sống hàm từ CBCT theo từng vị trí (đã đọc phần đầu và grep), đây là nguồn tốt cho bước căn giữa; trong phần đã đọc không thấy tự xoay trục. Đề xuất: viết sát BSR làm bộ sinh pose khởi đầu, đầu ra gắn `preset_source="bsr_observed"`, vẫn qua planner và `ReviewGraph`.

## 3. Đếm răng mất `MissedTeethCountDetectionOperator` `0x14143d420` (L3)

Vị trí răng n = 2..8. Nếu khoảng cách hai răng lân cận `≤ width[n−1]·1,4` thì đếm 1 răng mất, ngược lại 2.

| Bề rộng (mm), răng 1→8 | |
|---|---|
| Bảng A (global `0x142d83738`; suy ra là hàm trên) | 8,5 · 6,5 · 7,5 · 6,6 · 6,3 · 9,9 · 8,5 · 8,5 |
| Bảng B (global `0x142d83718`; suy ra là hàm dưới) | 5,2 · 5,6 · 6,6 · 6,7 · 6,7 · 10,7 · 9,0 · 9,0 |

Việc gán hàm trên/dưới dựa trên trị số bề rộng, chưa lần ngược được cờ chọn bảng. Hệ số 1,4 và hai bảng là heuristic của BSR, không phải ngưỡng lâm sàng.

## 4. `CrownPlanningOperator` `0x1414444d0` (chốt chặn L3, phần còn lại L2)

Kích thước đầu trừ 0,2; báo "too large" khi x > 25, y > 20 hoặc z > 25 mm; "too small" khi x < 2,5, y < 1 hoặc z < 3 mm; "Shift distance is too large" khi dịch > 15 mm; chặn NaN. Đi qua `MeshAlignmentForSegmentationOperator` `0x14147c4c0` (L2) và bước cắt cục bộ `0x14143f8f0` (L2, cầu R = 17 mm). Đây là chốt chặn đầu ra mạng nơ-ron, áp được cho mọi nguồn mão tự sinh.

## 5. Dựng volume DICOM `0x140ad1cd0` (L3)

| Bước | BSR | ImplantVN `ivn/geom/dicom_io.py` | OSS `Dental-CBCT-Viewer/src/core/dicomLoader.ts` |
|---|---|---|---|
| Hướng lát | từ chối khi tích vô hướng hàng/cột < 0,999999 | dung sai tuyệt đối 1e-4 | chỉ cảnh báo |
| Spacing | khoảng cách hai lát đầu (0 thì dùng instance number × thickness) | trung vị khoảng cách, có rel_tol | cảnh báo khi không đều |
| Lát trùng | "Overlapping slices" | từ chối | không thấy |
| Lát thiếu bên trong | nội suy tuyến tính từng voxel int16, có thông báo | từ chối | chỉ cảnh báo |
| Nghiêng gantry | thành phần lệch ≥ 0,001 thì dựng ma trận hiệu chỉnh (`+0x358`, cờ `+0x354`) | từ chối khi lệch ngang > 0,01 | không thấy |

ImplantVN chặt hơn (fail-closed). Rủi ro phía BSR: spacing lấy từ một cặp lát đầu. Nếu Owner muốn theo BSR, nội suy lát thiếu phải gắn `ESTIMATED` và ghi rõ lát nào.

## 6. Kiểm an toàn implant (đã có WP trước xác nhận)

`CImplantValidator`: implant–implant 3,0 mm, góc 15° (chỉ khi hai trục cùng chiều z), khoảng xét góc 100 mm, thần kinh 2,0 mm, dung sai ống hướng dẫn 1,5; UI `0x1405e59a0` dùng cùng mặc định. R-B-verify đã xác nhận các mục này độc lập (`0x140b2ade0`, `0x140b2e640`, `0x140b2eb30`, `0x140e18670`), nên **không phải phát hiện mới**. Lưu ý của R-B: nhánh gần song song trả khoảng cách trục mà không trừ bán kính; không sao chép lỗi này.

ImplantVN (`ivn/safety_link.py`) có cả ngưỡng khoảng cách lẫn góc, bắt buộc truyền vào, không có mặc định. OSS `dentistry-implant-planner/dentistry/plan_safety.py` dùng canal 2,0 / liền kề 1,5 / liên implant 3,0 mm kèm ngân sách sai số; `Dental-CBCT-Viewer/src/core/safety.ts` tính đoạn–đoạn trừ bán kính.

## 7. Mục khác

| Mục | VA / nguồn | Mức | Nội dung |
|---|---|---|---|
| Gợi ý đường viền máng | `0x140276f50` | L3 (mặc định đọc từ QVariant khởi tạo) | `SGS_GingivalMargin` buccal 1 / lingual 2; mở rộng mesial/distal 2 răng; không kéo tới răng nanh và răng xa; có cờ tự chạy `SGS_RunAutomatically` |
| Đặt implant theo răng dò từ CT | `0x14084fc10`, `0x14083f090`, `0x14084c880`, `0x14084e150` | L2 | dùng 0/1/2 răng lân cận; chống dò trùng (nửa khoảng cách răng trung bình); quy tắc 1,5× cho tiền hàm; cảnh báo răng quá gần |
| Xuất tọa độ | `0x1404d3ec0`, manual §22 | L2 | `[PATIENT]/[STUDY]/[FIDUCIALS]/[IMPLANTS]`, Cervical/Apical, tọa độ tương đối theo marker. `ivn/nav_export.py` là định dạng riêng |
| Đóng lỗ | `0x1402f8160` | L2 | spinbox 10..200, mặc định 55 |
| Xuất DICOM ẩn danh | `0x140f08570` | L1 | `CDicomSerieSaverGDCM` |

Preset drill/guide (`0x1406fbc80`) và căn scanbody/abutment (`0x14093ce20`) đã được R-02/R-03/R-09 xử lý.

## 8. Tài nguyên gốc (`01_Original_Archive-004.7z`, `AppAnatomy`)

Trích vào `/tmp/r11_assets`, không commit.

- **`help.pdf`** (trích chữ bằng PDFKit; đọc chọn lọc các trang): p7 cảnh báo phần mềm không xác nhận an toàn cho bệnh nhân; p32 downsampling; p34–35 đường panorama tự động và tay; p65 tiêu chí validation (khoảng cách implant, góc, thần kinh; **pin không được kiểm**); p74 đo mật độ HU; p79–82 ghép hai lần quét scan appliance (≥ 4 marker gutta); p91–93 đăng ký scan body; p110–117 quy trình máng (hướng lắp, undercut, brush, chữ); p119–121 chế độ endo (xoay quanh đầu tip); p127–128 xuất tọa độ GPI; p138–152 wizard (dò thần kinh tự động, chấm lỗ cằm tay, cửa sổ máng mỗi X răng, implant "Add Automatically" được cảnh báo là rất có thể sai); p233 preferences.
- **`handpieces.xml`**: 10 tay khoan, chiều dài long − short luôn 8,00 mm. Mặc định "Saeshin ACL" 28,39/20,39, khác "Custom" 28,08/20,08. Khác: Nouvag 28,59/20,59; Saeshin Latch 29,25/21,25; NSK-SGM 29,99/21,99; Mont Blanc 29,94/21,94; WH (và WH nối dài) 28,48/20,48; Impulsion 29,54/21,54; Traus CRB26 28,99/20,99. `config/presets/` chưa có bảng này.
- **`models.xml` / `CNNRuntime`**: tác vụ dò thần kinh (FNNNet, nervenet), phân đoạn răng CT, dò implant v3, phân đoạn hàm. Trọng số `.pt.enc` bị mã hóa: Deep1-2Implant-v2.1 284.797.450 B; crown stage 1 v5.6 ~226 MB; stage 2 v3.1 90 MB; hàm axial/lateral 53,6 MB; STLOrthoLandmarks 53,8 MB; PSmile 18 MB; đường thở 13,6/5,9 MB; STLAlignment 7,4 MB ×2; STLTeethSeg 3,6 MB.
- **`models/*.stl`** (byte): 5XM_fixture 91084; aligner_locator 9284; assistant_axis_x/y/z 3284; assistant_body 100084; assistant_head 810484; AUTOMATION_4.0mm 178884; blue_sky_cubes 238984; box_h5_a10 5249; hourglass 1485384; IC6780 563484; MagneticHolderCarvingCylinders 16084; MagneticHolderLower 63084; Upper 69484; platform 25584; snowman 283284.
- **`wizard.xml`**: 8 wizard (Surgical Guide Model STL 15 bước, Model CT 17, Impression CT 18, Impression CT+Markers 12, Impression Import 13, DICOM Model Import 12, Impression with Markers 6, Face Scan 8), 85 `wizardstep`, 1.478 action.
- `labs.xml` là danh bạ lab; `lma_small.xml` 97 landmark ceph; XML SpaceMouse là tài liệu API; `resources_demo.rcc/qml/Panel.qml` chỉ là khung demo. `CCephalometry`: 9 phân tích, 123 landmark, 196 phép đo (chỉnh nha, ngoài đường găng).
- **ChangeLog** 5.0.37.1: bật panel Validation trong wizard máng, offset ống nối mặc định 0,5 mm, phân đoạn CT tự động mặc định Full; cải thiện logic đặt implant tự động và thêm cảnh báo.

## 9. Việc còn mở

1. Đọc tay các mục L1: đặc biệt 1.477 hàm ẩn ≥ 2.500 B và các lớp điểm cao chưa mở (ví dụ `bsp::nats::IntraoralModelProcessor`, `geometry::CMesh`, `guide::CGuideModelCut`). Đây là phần lớn nhất chưa làm so với yêu cầu.
2. `BoneLimits`/`InclinationObjective`: cần probe L4 trên volume giải tích trước khi chuyển giao.
3. Đề xuất backlog: `docs/research/R-11_new_gaps.json`.
