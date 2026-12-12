# R-14 — Đọc sâu BlueSkyPlan.exe (bù phần auto-profile của R-11)

Ngày 13/12/2026. Chỉ nghiên cứu: không sửa `ivn/`, `slicer/`, tracker. Module `BlueSkyPlan.exe_7427C8405226`, image base `0x140000000`.
Nguồn: pseudocode trong `functions.sqlite`, hằng giải từ byte `.rdata`, `help.pdf`, liệt kê kho 7z. Không có probe L4, không chạy ca thật (không đổi code).

## 1. Mức phủ đạt được (mục tiêu của WP CHƯA đạt)

| Phạm vi | Tổng | L3 | L2 | còn L1 auto-profile của R-11 |
|---|---:|---:|---:|---:|
| Shard lớp P1/P2 | 732 | 9 | 19 | 704 |
| FUN 1-hop ẩn | 3504 | 8 | 11 | 3485 |

- Ghi vào coverage: 54 mục mang `wp=R-14` (32 `đã phân tích`, 22 `đã khảo sát`); nhiều mục nằm ngoài hai shard.
- Mục tiêu 80–150+ mục L3 và hàng trăm mục L2: **không đạt**. Trong 918 FUN ≥2500 B mới đọc một phần nhỏ.
- L3 ở đây là đọc thân hàm và giải hằng; chưa đối chiếu assembly. Câu nào dựa trên tên trường được ghi là suy luận.

## 2. Năm mục "chưa hiểu rõ": đã chốt

| Mục | Kết luận |
|---|---|
| `overlay::COIDensity` | Đầu dò HU một điểm (`0x140ee8770/9100/9b30`): voxel int16 gần nhất (cắt phần nguyên), ngoài volume = -1000, hậu tố " HU". Không trung bình lân cận. |
| `scene::CBDRulerWidget` | Thước tỉ lệ màn hình (`0x140dc3e20`, `0x140dc54d0`): vạch 1/5/10, nhãn mỗi 10. Không phải đo xương. |
| `0x140c62120` | Cung offset cho dây cung chỉnh nha (`alg::CBracketsWireCurveDetector`). Ngoài phạm vi implant. |
| `0x1402298c0` | Đóng gói "Export Navigation Data (*.genxa)": `dvt.bin`, `bone.stl` (mask hoặc đẳng trị 700 HU), `nerveL/R.stl`, `planning.xml`. |
| `0x1402001d0` | Tham số mặc định Taubin trọng số Gauss: σ²=4, λ=0.5, μ=-0.51. |

## 3. Phát hiện chính

### 3.1 Tự đăng ký IOS↔CBCT — `geometry::JawMeshFitting` `0x140b6bb90` (L3; tối ưu bên trong L2)
1. CNN tìm răng trong volume; gán răng trên lưới, cần ≥3 (`0x140b6d780`).
2. Khởi tạo cứng từ tâm răng ghép **theo mã số răng**, ≥3 cặp (`0x140b6fbb0` → `0x140e23720`).
3. Crop hộp tâm răng: x/y +25 mm; z 30 mm một phía, 7.5 mm phía kia (`0x140b6f660`).
4. Tiền xử lý: M=min(max,3500), L=min(M−1000,2500), thang 1.5·M, làm trơn (`0x140e1fc10`).
5. Cost = phạt góc (`0x140b6a910`, trọng số nội suy smoothstep khi vượt ngưỡng 3° hoặc 15°) × Huber theo hướng (0.1, 1000; `0x140e26340`, công thức phần dư chưa giải).
6. Đa phân giải lũy thừa 2, mặc định 4 mức (`0x140e20a10`). Ý nghĩa các trường cấu hình ở `0x140b6f860` là suy luận.

### 3.2 Sinh máng
- Bộ phân loại voxel `0x140df77c0` (L3), thứ tự ưu tiên: trụ loại trừ (+0x4e8) → đối tượng ưu tiên (+0x4a0) → +0x1e0 → lớp lớn nhất của sleeve/ống hở → đặc/rỗng → trụ loại trừ (+0x500), vật thể, bbox, thân.
- Sleeve `0x140eaf660`: 3 = lỗ khoan, 2 = gờ đặc, ngược lại tra bản đồ độ cao.
- Ống hở chữ C `0x140eb10a0`: vành khuyên trong cửa góc [a0,a1] là đặc, phần còn lại rỗng (cửa sổ bên).
- Chuỗi `0x140b0f150`: marching cubes → giữ thành phần lớn nhất và xóa thành phần <50% số mặt (`0x140b585d0`) → Taubin λ=0.35+0.0333·R, μ=−λ−0.01, ≤15 lượt → decimate 0.75 → face hugger (góc tối đa 20°, bước 0.3·d).
- `CSurfaceClosingAlg` `0x140bbcc10`: mesh→volume → đóng hình thái (2.0, 5.0) → MC 3/R → Taubin λ=0.4+0.0333·R.
- `CClosedModelWithHolesGenerator` `0x140d52860`: volume bước 1/R + lỗ → MC → Taubin → decimate 0.25 rồi 0.75 → xóa thành phần <10%.
- `CGuideModelCut::evaluateRegions` `0x140e07280`: score=(A/n)·k/R+(1−k)·A/maxA, R=max(A/n), k=min(1,1/(nvùng−2)); tùy cờ lấy trung bình với C/maxC.
- Đính chính ghi chú đọc dở trong đợt này: `0x140aa1210` **không** phải decimate, mà xóa thành phần có số mặt < N.

### 3.3 Làm trơn
`0x140aa2660`: w=exp(−|d|²/(2·4)). Biến thể máng `0x140e1c120`: w_j=1−|e_j|²/Σ|e|². Cả hai bỏ đỉnh biên.
Suy luận số học: ở cạnh 0.1–0.5 mm, trọng số Gauss nằm trong 0.97–1.0, tức gần đồng đều. Chưa benchmark.

### 3.4 Kiểm tra implant — `data::CImplantValidator` (L3)
Mặc định `0x140b2ade0`: 3.0 mm, 15°, AngleCheckDistance 100 mm, TK 2.0 mm, ống dẫn 1.5 (đã biết từ R-B; `+0x14`=6.0 chưa rõ tên).
Phần bổ sung (`0x140b2e640`, `0x140b2eb30`, `0x141a2b620`):
- Khoảng cách tính giữa hai trụ, r=max(+0x1c4,+0x1c8)/2 (thân `0x140e18670` mới đọc một phần).
- Lỗi góc chỉ khi góc >15° **và** z1·z2>0 (cùng hướng hàm) **và** khoảng cách <100 mm.
- TK: khoảng cách đoạn đường TK đến trụ implant trừ một bán kính (suy luận là bán kính ống) <2.0 mm.

### 3.5 Đo và phần khác
- `COIDistance` `0x140ee7d50` Euclid; `COIAngle` `0x140ee1480` atan2(|a×b|,a·b), góc định hướng 0..360.
- `CEdgeWeightsSolver` `0x1405ccf00`: trọng số sigmoid vmax−(vmax−vmin)/(1+exp(−10(t−0.5))), kẹp ≥vmin.
- Đặt implant theo răng dò từ CT (`0x14084c880`, `0x14084fc10`): trùng nếu cách răng kề ≤ d_tb/2; nhận răng nếu cách mão <2·d_tb; cảnh báo nếu xy <1.5·d_tb.
- Mặc định dẫn đường `0x1406fbc80`: preset `config/presets/guide_bsr_observed.json` đã có các giá trị mũi khoan chính.
- `IntraoralModelProcessor` `0x140775d90` (L2): ModelImportQuality >250k / >500k mặt / không giảm.

## 4. Tài nguyên
- `help.pdf` (246 trang): đọc mục lục và các trang chọn lọc (implant 62–66, đo 74–75, phân đoạn 105–108, máng 110–117, scanbody 91–93, endo 119–121, wizard 134–141, denture 187–193). Cephalometry chỉ thấy dòng liệt kê (tr. 13, 17); không đọc thêm chương nào.
  - Kiểm tra implant: ba tiêu chí khoảng cách, góc, thần kinh; chốt (pin) không được kiểm.
  - Scanbody: chọn mẫu catalog, bấm lên đầu scanbody rồi khớp, chỉnh tay được.
  - Wizard: chỉ tự thêm răng/mão khi mất liên tiếp không quá 3 răng.
- `Deep1-2Implant`: kho chỉ có `Deep1-2Implant-v2.1.pt.enc` (284 797 450 byte), đã mã hóa; không giải mã, không có metadata kèm theo.
- `AppAnatomy/.../qml/Panel.qml`: 63 byte, khối demo một `Rectangle` màu; không có logic.

## 5. BSR so với OSS và `ivn/`

| Mảng | BSR | OSS đã đọc | `ivn/` | Đề xuất |
|---|---|---|---|---|
| Đăng ký | khởi tạo theo mã răng, phạt góc, Huber hướng | `AREG_IOSCBCT.py`: thân răng, lọc pháp tuyến 0.5, ngưỡng men đọc từ ảnh, cảnh báo trôi >1 mm; `registration.ts`: ICP cắt tỉa | `reg_auto.py` không dùng mã răng; `reg_crown.py` đã theo AREG | thêm khởi tạo theo mã răng làm ứng viên, giữ nguyên cổng |
| Vỏ máng | volume + phân loại ưu tiên | `guideBuilder.ts`/`guideGeom.ts`: CSG manifold, thanh quét + trụ | `guide_body.py` SDF | giữ SDF; xét thêm ống hở theo góc |
| Kiểm khoan | lỗi theo cặp implant/TK | `guideValidate.ts`: overshoot 2 mm, thành ≥1 mm (hằng của OSS) | `multi_implant.py` kiểm góc mọi cặp | xét điều kiện cùng hướng hàm |
| Làm trơn | Gauss/độ dài cạnh | DentCraft `smooth.rs`, `meshes.py`: đồng đều | `mesh_ops` đồng đều/cotangent | giữ nguyên; chưa có bằng chứng BSR hơn |

`SurgicalGuide.py` (Slicer-FSP) chỉ được grep: dùng Dynamic Modeler Hollow + Segment Editor margin.

## 6. Còn mở
- 704 lớp và 3485 FUN trong hai shard vẫn là L1 auto-profile: không nên coi là đã đọc.
- Chưa đọc trong đợt này: các toán tử `aif` còn L2/L1 (Inclination, CrownPlanning, MeshAlignmentForSegmentation, AutomaticTreatmentPlanning), `data::CDicomSerieSaverGDCM`, `data::CBlueDentExamination`, `scene::CSceneBD*`, `osg::CScanbodyVisualizer`, `CXlabInterface`.
- Ba hàm đã có ghi chú sâu hơn của WP khác (`0x140b107d0`, `0x140bbe000`, `0x140bbe0d0`) được giữ nguyên.

## 7. Phụ lục: mục ghi coverage
| Mức | Khóa |
|---|---|
| L3 | `1402001d0` |
| L3 | `1402298c0` |
| L3 | `1406fbc80` |
| L3 | `14084c880` |
| L3 | `14084fc10` |
| L3 | `140aa1210` |
| L3 | `140aa2660` |
| L3 | `140b585d0` |
| L3 | `140b586e0` |
| L3 | `140b6bb90` |
| L3 | `140b6f660` |
| L3 | `140b6fbb0` |
| L3 | `140c62120` |
| L3 | `140df9b50` |
| L3 | `140e1c120` |
| L3 | `140e1fc10` |
| L3 | `140eaf660` |
| L3 | `140eb10a0` |
| L3 | `141a28e00` |
| L3 | `141a3bed0` |
| L3 | `data::CImplantValidator` |
| L3 | `geometry::AngularDistanceCostFunction` |
| L3 | `guide::CClosedModelWithHolesGenerator` |
| L3 | `guide::CGuideGenerator` |
| L3 | `guide::CGuideModelCut` |
| L3 | `guide::CGuideVolume` |
| L3 | `guide::CSurfaceClosingAlg` |
| L3 | `meshtools::CEdgeWeightsSolver` |
| L3 | `overlay::COIAngle` |
| L3 | `overlay::COIDensity` |
| L3 | `overlay::COIDistance` |
| L3 | `scene::CBDRulerWidget` |
| L2 | `14083f090` |
| L2 | `140aa1c50` |
| L2 | `140b58810` |
| L2 | `140b6f860` |
| L2 | `140b723f0` |
| L2 | `140d49750` |
| L2 | `140e04570` |
| L2 | `140e20a10` |
| L2 | `141466360` |
| L2 | `aif::operators::DensityVolumeResizingOperator` |
| L2 | `aif::operators::InertiaTensorMeshTransformingOperator` |
| L2 | `aif::operators::MeshCuttingBySphereOperator` |
| L2 | `aif::operators::MeshCuttingOperator` |
| L2 | `aif::operators::MeshDecimationOperator` |
| L2 | `aif::operators::MeshHorizontalOrientationOperator` |
| L2 | `aif::operators::MeshVerticalOrientationOperator` |
| L2 | `bsp::nats::IntraoralModelProcessor` |
| L2 | `geometry::OrientationAwareHuberCostFunction` |
| L2 | `guide::CImplantGuideGenerator` |
| L2 | `guide::CReversedModelCut` |
| L2 | `omtools::CMeshInflate` |
| L2 | `osg::OSGTreeAnalyser` |
