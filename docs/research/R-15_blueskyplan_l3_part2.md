# R-15 — Đọc sâu `BlueSkyPlan.exe`, phần 2 (tiếp R-14)

Ngày 13/12/2026 · Chỉ nghiên cứu, không sửa code · RESEARCH ONLY.

## 0. Mức kiểm chứng và phạm vi thật

- Nguồn chính: pseudocode trong `x/tech/functions.sqlite` + hằng `.rdata` đọc từ file EXE đã trích. **Không** đối chiếu assembly, **không** probe L4, **không** chạy ca thật.
- Đã ghi vào coverage (wp=R-15): **32 mục L3 + 30 mục L2** (22 lớp, 40 hàm).
- **Không đạt mục tiêu**: theo hai shard R-15, mới đánh dấu **25/710** lớp và **11/3491** hàm `FUN_*`. Phần còn lại vẫn chưa đọc trong đợt này.
- Chỉ quét lướt, **không đánh dấu**: `COIMarker`, `CLandmarksGroup`, `CCephalometryVisualizersGroup`, `CPlatformsView`, `CScanbodyVisualizer`, `CArticulationPinArmVisualizer`.
- `COIAngle`, `COIDistance` đã L3 ở R-14; `CBlueDentExamination` đã L3 ở R-11.
- Tìm theo tên `ExportSTL`, `GetImplantProperties`, `ConnectTeethChains`, `GetMeshLabelComputeContact` trong `meta_functions`: không có kết quả.

## 1. Ghi DICOM (`data::CDicomSerieSaverGDCM`, `0x140f08570`) — L3

| Hạng mục | Quan sát |
|---|---|
| Định dạng voxel | Int16 một kênh, 16/16/15 bit, intercept 0, slope 1 |
| Hình học | Cosine hướng đơn vị; gốc z của lát i = z0 + i·dz; PixelSpacing "x\y"; có SliceThickness. Không thấy lệnh ghi (0020,0037) tường minh |
| Voxel bị mặt nạ loại | −1000 |
| Tag bệnh nhân/thiết bị | ID, giới, ngày sinh, ghi chú, Manufacturer "3Dim Laboratory", model, patient position, mô tả study/series, modality, ScanOptions |
| UID | SOPClass, Study, Series |
| Nén (tuỳ cờ) | TransferSyntax số 14 theo enum GDCM. **Suy luận** từ thứ tự enum: JPEG 2000 lossless |
| Multiframe | Khi mã media storage thuộc {9,15,20,21,68,84}. Ý nghĩa từng mã là suy luận |
| Tên file | `<tiền tố>\<tên><i>.dcm` |

## 2. `geometry::CMesh` (OpenMesh TriMesh) — L2

- Thể tích = Σ định thức / 6 (chạy OpenMP), phụ thuộc hướng mặt.
- Đếm vòng biên; kiểm kín (mỗi cạnh đúng 2 mặt); kiểm đỉnh manifold; đếm thành phần liên thông.
- Dọn tô-pô (`0x140db42d0`): cụm dưới 4 đỉnh được gỡ rồi thêm lại. Hành vi chính xác chưa chắc.
- Trong bảng hàm ảo của riêng `CMesh` không thấy smoothing, normals hay IO.

## 3. `MeshAlignmentForSegmentationOperator` (`0x14147c4c0`) — L3 (hàm chính), L2 (hàm phụ)

1. Ứng viên mặt cắn: điểm cao nhất mỗi cung 18° (20 ô).
2. Trích mảng 10, kiểm hình móng ngựa trên 360 ô góc: khe lớn nhất < 30° thì giữ nguyên; > 60° thì coi là cung hàm và xoay về giữa khe.
3. Không phải móng ngựa: chạy thêm toán tử dựng thẳng đứng.
4. Cắt cầu bán kính `max(H − 10, 60)`, tâm (x,y) của hộp bao, z = min.
5. Chia đôi 5 bước độ sâu mặt cắt 7–20 mm dưới đỉnh; chấp nhận khi thành phần lớn nhất còn ≥ `min(50, 0.8·gốc)` theo x và y; không đạt thì không cắt.
- Lưu debug `cutMeshTransformedByBitePlaneN.stl`, `principalAxesTransformed.stl`.
- Tìm góc ngang (`0x14148ed10`, L2): bước 2° đến 360°, điểm phạt đối xứng từ `0x14148f660` (dò toạ độ tâm theo hai hướng).

## 4. `CrownPlanningOperator` (`0x1414444d0`) — L3

- Chuỗi: căn hàm (§3) → FD2 mesh đỉnh (`0x14146a4a0`) → sinh thân răng (`0x14143f8f0`).
- Sinh thân răng: cắt cầu R = 17 tại (x, y, z+2); cắt hai mặt trái/phải; tỉa theo góc pháp tuyến 0.15π (trái), π/4 (phải); cắt lại nếu > 5 rồi > 3 mm; nối `connectionPoints`; nâng nếu > 0.1; biến thể nghiêng.
- Chặn đầu ra: kích thước trừ 0.2; tối đa 25/20/25; tối thiểu 2.5/1/3 (x/y/z, mm); lệch > 15 mm thì ném lỗi; kiểm NaN.
- Trong các thân hàm này **không thấy** chuỗi hay lời gọi mạng nơ-ron. R-11 mô tả đoạn chặn là "đầu ra mạng nơ-ron": cần người thanh tra kiểm lại, tôi chỉ dựa trên tên gọi trực tiếp.

## 5. `AutomaticTreatmentPlanningOperator` (`0x141439880`) — phát hiện chính

- Chọn điểm khởi tạo gần điểm đã cho (ngưỡng d² < 1e5), cắt cầu, tuỳ chọn cắt phẳng.
- Byte cờ `+0x2e1`: 0 (mặc định trong ctor) đi pipeline `0x141438510` (R-11 đã đọc); khác 0 đi **bộ tối ưu phạt `0x1414368c0`**. Hai nhánh này K6 đã mô tả.
- **Điểm mới:** hàm UI `0x1406d5470` ("Automatic implant alignment") là nơi gọi trực tiếp duy nhất thấy được trong `meta_calls`, và nó đặt cờ = 1 vô điều kiện (`0x14143b0e0`). Vậy đường UI chạy **nhánh tối ưu phạt**, không phải `0x141438510`. Gap `R11-AUTOPLAN-CENTERING` (P1) và `-INCLINATION` lấy từ nhánh kia: Lead nên xét lại ưu tiên. Đây là phân tích tĩnh, chưa chạy BSR.
- Cùng hàm UI báo ba loại cảnh báo sau khi đặt: sát/cắt chân răng, sát/ra ngoài biên xương, sát/cắt đường thần kinh.

### 5.1 Tham số (ctor `0x1414344c0`)
Trọng số [30, 0, 85, 150, 85, 20, 20, 25, 1.3, 0.2, 1.5, 2.0]; mốc xương 500; mốc chân răng 1200. Nhãn `bsr_observed`, chưa được bác sĩ duyệt.

### 5.2 Biến và ràng buộc
Khối con (20, 20, 25); 6 biến (dịch xyz, 2 góc, bán kính; bán kính khởi tạo 2.5); hệ số tỉ lệ [1,1,1,6,6,6]; vị trí ±5 mm; góc ±π (cận z mở thêm −5 tuỳ hàm); coi là răng cửa khi |x| < 10. Thuật toán tìm kiếm là VNS (đã giải mã ở K15, đã port cấu trúc vào `ivn/vns_refine.py`; đợt này không đọc lại). Tích phân voxel chạy OpenMP.

### 5.3 Ngưỡng tự thích nghi (`0x141439020`)
- Xương = đầu cửa sổ 400 HU chứa nhiều voxel nhất (chỉ xét bin ≥ 25% tích luỹ).
- Chân răng = giá trị cao nhất mà phía trên còn > 10% voxel, hoặc ≤ xương + 700.
- **Mâu thuẫn cần kiểm:** K6 ghi ngưỡng lấy từ "khoảng trống lớn nhất của phân bố mật độ" (mức TB). Thân hàm đọc đợt này cho quy tắc ở trên.

### 5.4 Lớp voxel (`0x141487f40`) và điểm phạt (`0x141487840`)

| Lớp | Vùng | Phạt |
|---|---|---|
| 0 | Vỏ bán kính 0–1.5 mm | mật độ < xương: 30·(1.5 − 0.5d); mật độ > chân răng: 20·(1.5 − d/1.5) |
| 1 | Vỏ 1.5–2 mm | mật độ < xương: như trên |
| 2 | 4 mm phía trên platform | trọng số 85, giới hạn sâu 1 hoặc 3 mm theo cờ (ánh xạ cờ → răng cửa chưa chắc) |
| 3 | 2 mm quá chóp | dưới xương: trọng số 0; trên chân răng: 20 |
| 4 | Trong lòng implant | trên chân răng: 25 |
| 5 | Ngoài vùng xét | bỏ |

- Vật cản: `max(0, (r+2)² − d²)` tới đoạn trục implant khác.
- Thể tích: phần trụ r+2 ra ngoài khối phạt `thể tích × 1000` (`0x14144ddc0`).
- Gộp (`0x1414869a0`, L2): trung bình theo số voxel, cộng số hạng độ sâu (2.0), độ dời (1.5), góc (1.3), bán kính < 2.5 (0.2). Ánh xạ trọng số ↔ số hạng ở bước gộp mới ở mức L2.

## 6. Đo sọ mặt

- `cephalometry.xml` (7z gốc) khai báo landmark, đường, phép đo và 9 bộ phân tích: Steiner, Modified Steiner, McNamara, Wits, Tweed, Oslo, Ricketts Lateral, Ricketts Frontal, Jefferson.
- `CCephalometryMeasurementVisualizer` (L2) dựng hình góc/đường theo loại phép đo; `...MeasurementEH` lấy điểm + pháp tuyến bề mặt. Trong các thân đã đọc **không thấy** phần tính trị số; chuỗi "cephalometry.xml" không xuất hiện trong pseudocode. Nơi tính trị số chưa tìm ra.

## 7. Phần khác

- `CXlabInterface::OnObjectsChanged` (`0x1408dbad0`, L2): đồng bộ dữ liệu với lab (guide_uid, setId, geometryId, abutmentStorageId, cờ exportable/modified, wizard, tên "D - Mandibular/Maxillary"). Không có thuật toán hình học.
- `CCenterDistanceConstraint` (L3): chiếu lên cầu bán kính (+8) khi d² ≥ giá trị (+0x10). `CPlaneDistanceConstraint` (L3): kẹp khoảng cách có dấu vào [0, max].
- Trọng số cạnh đường cong răng (L2): `(1 − chuẩn hoá)·0.9 + 0.1`, gộp khoảng cách mặt phẳng/seed/hướng/mặt sau.
- `CVolumeEM` (L3): bảng tra int16 từ hỗn hợp Gauss (phương sai ≥ 0.001; so hai lớp hoặc ngưỡng 0.05 cho một lớp).
- Nhóm `guide::*RM*` (L2): phép toán thể tích theo ray-map (dexel). `DSModelModifier` bắt đỉnh chọn vào trụ mũi khoan (góc < π/6; biến thể GT 35°).
- Chuỗi mesh máng `0x140b10d30` (L2): lọc thành phần 0.5 → Taubin (giá trị R·0.0333+0.35) → decimate 1/(R·300) → face hugger. Khớp chuỗi R-14.

## 8. Đối chiếu OSS và `ivn/`

| Chủ đề | BSR | OSS đã đọc | `ivn/` | Quyết định đề xuất |
|---|---|---|---|---|
| Ghi DICOM | CT Int16, nén tuỳ chọn, tag bệnh nhân | `dentistry-implant-planner/worker/rtstruct.py::_derived_series`: CT từng lát, ghi đủ ImageOrientationPatient và vị trí từ ma trận hướng, Explicit VR LE | `geom/dicom_write.py` chỉ cho phantom/test | Nếu cần xuất ca thật: lấy cách ghi hình học của OSS (đủ 0020,0037), không chép cách BSR |
| Kiểm mesh | volume, biên, kín, manifold, thành phần | `DentCraft/crates/dentcraft-mesh/src/topology.rs`, `measure.rs`: thêm kiểm hướng mặt nhất quán; thể tích lấy gốc tại đỉnh (ổn định hơn khi xa gốc) | `mesh_qc.check_mesh` chỉ có mặt suy biến + cạnh non-manifold; `ios_close`, `mesh_ops`, `guide` có biên/thể tích riêng | Không mở gap; nếu gộp thì theo DentCraft |
| Căn hướng cung hàm | hình học + đối xứng, không cần nhãn răng | `SlicerAutomatedDentalTools/AREG_IOS/AREG_IOS_utils/orientation.py`: cần 4 răng có Universal_ID | `seg_runner.py` không thấy bước đổi hướng/cắt | BSR dùng được khi chưa có nhãn; chỉ áp dụng nếu A/B cho thấy phân đoạn tốt hơn |
| Tự đặt implant | VNS + phạt theo mật độ voxel + vật cản | Tìm theo từ khoá trong 4 repo planner không thấy bộ tối ưu tương đương; `dentistry/ridge.py` chỉ đo vị trí (mới xem danh sách hàm) | `vns_refine.py` mang cấu trúc VNS của BSR, giữ mục tiêu maximin mm; số hạng mật độ bị loại có chủ ý (K15, luật 6) | Owner quyết có đưa phạt mật độ vào làm xếp hạng phụ không; không thay cổng an toàn |

`dentistry/metrics.py::directed_error` (tách sai số hướng vào/ra) cũng đã đọc; đáng dùng khi đánh giá phân đoạn kênh thần kinh.

## 9. Còn mở

- 685 lớp và 3480 `FUN_*` trong hai shard; sáu lớp hiển thị ở §0.
- Cách tính ngưỡng xương (mâu thuẫn K6, §5.3), nơi tính trị số đo sọ mặt.
- Cần thanh tra độc lập (codex2/gpro) trước khi nghiệm thu; riêng §5 nên đối chiếu assembly.
