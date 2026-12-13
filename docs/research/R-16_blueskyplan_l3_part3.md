# R-16 — đọc sâu BlueSkyPlan.exe phần 3

Module: `BlueSkyPlan.exe_7427C8405226`. Địa chỉ dạng VA. Mức kiểm chứng: **chỉ phân tích tĩnh** (pseudocode, hằng `.rdata`, một số đoạn assembly). Chưa probe chạy, chưa ca thật `real_lower`/`real_upper`, chưa nghiệm thu lâm sàng.

## 0. Độ phủ (mục tiêu KHÔNG đạt)

| Shard | Tổng | Ghi bởi R-16 |
|---|---|---|
| `R-16_BlueSkyPlan_L23.jsonl` | 685 | 110 |
| `R-16_hidden_FUN_L23.jsonl` | 3475 | 8 |

Toàn bộ mục coverage mang `wp=R-16`: 151 (43 L3, 108 L2), gồm cả hàm ngoài shard. Phần lớn L2 của lớp UI/visualizer dựa trên đọc hàm riêng chính, nhiều chỗ ở dạng rút gọn (chỉ dòng tính toán); không coi là đã đọc trọn lớp. Cụm `FUN_` ẩn gần như chưa được làm có hệ thống.

## 1. Điểm mở từ R-15

### 1.1 Nơi tính trị số đo sọ: `0x140a3c2e0`
Switch theo kiểu phép đo (`+0x48`):

| Kiểu | Phép tính |
|---|---|
| 0 | khoảng cách 2D hai điểm |
| 1 | góc. Cờ `+0x4c` bit0 tắt: `acos(dot đơn vị)·57.2958` (0..180); bật: `atan2(cross, dot)` có dấu. Đầu vào: hai đường (`+0xa0`, mỗi phần tử 0xe0) hoặc 3/4 điểm (`+0x50`). Bit2: `±180 − wrap(v)`; bit1: gói về [−180,180] |
| 2 | khoảng cách điểm–đường |
| 3 | có dựng đường vuông góc |
| 4 | `|d1 + offset(+0xc8) − d2|` |
| 5, 6 | khoảng cách giữa hình chiếu lên một đường (kiểu Wits; 6 dùng đường vuông góc); đổi dấu khi `+0xb8<0` và `dot<0` |
| 7–9 | không tính gì |
| 10, 11 | tổng / hiệu hai phép đo con (assembly `vaddsd` 0x140a3d056, `vsubsd` 0x140a3d0ab) |

Hàm phụ: góc không dấu `140a3d3d0`, có dấu `140a3d4c0`, góc hai đường `140a3d690`, giao hai đường 2D `140a3d8e0` (loại khi det<1e-4), chiếu điểm `140a3d800`, điểm–đường `140a3e070`, wrap `140a3d650`. `data::CCephalometricAnalysisManager` chỉ quản lý snapshot.

### 1.2 DICOM (bảng chuỗi GDCM trong `.rdata`)
- TransferSyntax (bảng `0x142b097d0`): #14 = `1.2.840.10008.1.2.4.90` (JPEG 2000 lossless).
- MediaStorage (bảng `0x142b094a0`): tập multiframe {9,15,20,21,68,84} = Enhanced CT, Enhanced MR, MF grayscale byte SC, MF grayscale word SC, Segmentation, Enhanced PET.

### 1.3 CrownPlanning / MeshAlignment / CMesh / CXlabInterface
Hai operator đã L3 từ R-15. `CMesh`: trong phần đã xem không thấy thuật toán lớn chưa đọc. `CXlabInterface`: các hàm >400B đã lướt là undo, nhật ký/autosave wizard, đồng bộ lab, hộp thêm răng ảo (có scale răng, `0x1408de800`); không thấy tính toán CAD hay xuất riêng.

## 2. Cổng an toàn implant (`data::CImplantValidator`)

**Phần lớn đã biết** (R-B, R-11, R-14, K16, ma trận B07–B10): mặc định 3.0 mm / 15° / 100 / 6.0 / 2.0 mm / 1.5 / mask 0x7f, hình học cặp implant và implant–thần kinh, bảng mã 2/4/8/0x10/0x20/0x40. R-16 đọc lại và khớp. Bổ sung so với R-B §2.2:

- `+0x1c` (1.5) là dung sai dùng trong kiểm va chạm **ống dẫn phần mềm – mô hình**: `0x140b2b240` cờ `0x40` → `0x140b2f340` → `0x140b2c690` (trụ sleeve ở offset `+0x510` + kit `+0x14`, trừ dung sai `+0x578`; mesh qua `0x140a2be00`). Hình học chi tiết mới ở L2.
- Cờ điều phối: `&6` cặp implant, `&8` thần kinh, `&0x10` độ sâu khoan (`0x140b2e560`: implant dài ≥0.1 và không kit nào đáp ứng), `&0x20` cảnh báo kit (`0x140b2efa0`), `&0x40` ống dẫn.
- UI `0x1405e59a0`: góc-xét tối đa 200, dung sai ống tối đa 4, bước 0.1.
- `+0x14` (6.0): vẫn chưa rõ. Số điểm lấy mẫu thần kinh lấy từ trường `+0x14` của đối tượng nerve, không phải của struct validator.
- `0x140e18670` thay mỗi trụ bằng mặt cắt chữ nhật: là xấp xỉ, đã được ImplantVN bác bỏ có test (B08).

## 3. Phát hiện khác (chưa thấy trong docs trước)

| VA | Nội dung | Mức |
|---|---|---|
| `0x140b249e0`, `140b24690`, `140b23a10`, `140b25900` | `CInteractiveCurve`: điểm điều khiển 36 byte (vị trí + hướng); hướng lerp rồi chuẩn hoá; tham số gần nhất = điểm điều khiển gần nhất + 6 lần chia đôi; bảng cung 16 mẫu/đoạn | L3 |
| `0x140b5ab40` | `CGuideWithHolesGenerator`: bảng 4 double viền kim loại (`+0x5a8..0x5c0`, đọc ở `14095f290`) chọn theo đường kính ≤4.3 mm; lọc implant theo dấu z | L2 |
| `0x140df7d20` | sleeve hợp lệ: mesh ≥3, d_ngoài > d_trong > 0, cao > 0 | L2 |
| `0x140e15290` | xoay abutment = acos·dấu·180/π, kẹp [−90,90], lưu implant `+0x4c8` | L2 |
| `0x14021f6b0` | `CMaskedThresholdFunctor`: siêu lấy mẫu (2R+1)³ tam tuyến, bước 0.5/R; trong nếu số mẫu thuộc [lo,hi] > p·(2R+1)³ | L2–L3 |
| `0x140de23f0` | `CCurvedSlice`: lấy mẫu cột tại (i+0.5)·L/N, ngoài thể tích đánh −1 | L2 |

Đường kính sleeve (`140976000`: ghi đè `+0x54c`, nếu không thì kit `-innerDiameter`, mặc định 4.95; `140976550`: max(ghi đè, trong + 2·kit `+0x580`)) khớp dossier R-02/R-03.

## 4. Đối chiếu OSS và ImplantVN

| Mảng | BSR | OSS đã đọc | ImplantVN | Chọn |
|---|---|---|---|---|
| Implant–implant | 3 mm, góc 15° chỉ khi d<100 và cùng dấu z; trụ xấp xỉ | `dentistry-implant-planner/dentistry/plan_safety.py` (3.00 mm, không trừ sai số vì hai khối do người đặt); `Dental-CBCT-Viewer/src/core/safety.ts` (đoạn–đoạn trừ bán kính) | `multi_implant.check_implant_pairs` GJK nón cụt, ngưỡng bắt buộc | Giữ ImplantVN hình học (B08/B09); số 3 mm/15° chỉ làm preset đề xuất |
| Implant–thần kinh | 2 mm sau khi trừ bán kính ống; không tính mũi khoan | `plan_safety.py` (2.00 mm, trừ p95 0.46); `safety.ts` | `safety_link` có mũi khoan + trừ sai số | ImplantVN/OSS bảo thủ hơn BSR |
| Đường khoan | chỉ kiểm độ dài kit (0x10) | `guideValidate.ts` (`DRILL_OVERSHOOT_MM=2`, lỗ sát nhau, kênh hẹp) | `guide.drill_depth_mm`, `safety_link` mũi–ống | Ý kiểm lỗ sát nhau của OSS đáng xem sau |
| Sleeve – mô hình | có kiểm, dung sai 1.5 (mã 0x40) | `guideValidate.ts` không kiểm sleeve–răng | `guide.sleeve_clearance_to_mesh` **không có nơi gọi** trong `ivn/`, `slicer/`, `scripts/` | GAP (R16-GUIDE-SLEEVE-MODEL-COLLISION) |
| Đo sọ | `0x140a3c2e0` + `cephalometry.xml` | không thấy trong phần đã tìm (grep `.py/.rs/.ts`) | chưa có | Để sau, ngoài đường găng |

## 5. Chưa chắc / chưa làm
- [CXM] Ý nghĩa `+0x14` (6.0) của validator; bit0 của mask; hình học đầy đủ của `0x140b2c690`.
- `meshtools::CMeshCullingEntry` (`0x140d59a40`) mới xem lướt.
- Chưa probe L4, chưa chạy pytest (không đổi code), chưa chạy Slicer/ca thật.
