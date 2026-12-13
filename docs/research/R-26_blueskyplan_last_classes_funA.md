# R-26 — 285 lớp ứng dụng cuối của BlueSkyPlan.exe + FUN_* >= 500B phần A

Phiên `claude/pro`, 2026-12-13. Nghiên cứu tĩnh trên `functions.sqlite` (immutable) và `.rdata` của `BlueSkyPlan.exe` giải nén từ `01_Original_Archive-004.7z` vào thư mục tạm. Không chạy binary BSR.

## 1. Mức đọc thật (đọc kỹ trước khi dùng số)

| Nhóm | Tổng | L3 | L2 | L1 | Giữ mức cũ >= L2 |
|---|---|---|---|---|---|
| Lớp | 285 | 1 | 275 | 9 | 0 |
| FUN_* >= 500B | 1369 | 0 | 129 | 1234 | 6 |

**Phạm vi giao CHƯA đạt:** mục tiêu 100% L2/L3 không đạt. 1234 hàm và 9 lớp chỉ ở L1. Tổng pseudocode nhóm hàm khoảng 11 triệu ký tự, không đọc hết được trong một phiên.

- L2 của lớp: đọc thân phương thức riêng (dạng rút gọn, có chỗ cắt phần đuôi), phần lớn là dtor, thunk signal, Qt/OSG. Quy ước theo slot đại diện như R-23.
- L2 của hàm: đọc thân rút gọn, hoặc thân trùng sau chuẩn hóa tên/hằng số với một đại diện đã đọc (Ceres context, storage template, `list too long`).
- L1: chỉ có digest (chuỗi, call có tên, hằng số, số vòng lặp/nhánh). Không coi là đã đọc luồng.
- L1 của 9 lớp: CCardinalSpline, ClipperLib::Clipper, aif::UndirectedGraph, NavigationDataProvider, CDentalCurve, CGuideWithDrillStopsGenerator, UniformRemesherT, hai lớp Taubin.

Phân loại digest của 1234 hàm L1 (theo chuỗi/call, chỉ là gợi ý):

| Nhóm | Số hàm |
|---|---|
| khong co chuoi/call dac trung | 517 |
| Qt UI | 322 |
| OSG scene | 126 |
| STL template | 76 |
| khac | 75 |
| HDF5 | 55 |
| torch | 20 |
| Ceres | 12 |
| BSP CAD xMesh | 12 |
| storage template | 12 |
| VTK | 7 |

Nhóm "Qt UI", "OSG scene", "khac", "khong co chuoi/call dac trung" còn có thể giấu quy tắc; nên đưa vào đợt quét sau.

## 2. Phát hiện

### 2.1 Mở lại dự án: đối chiếu kích thước implant với catalog (gap R-26-01)
`CImplant` nạp dự án ở `0x14096d9e0`, ghi ở `0x14096cc70`, định dạng theo version (ngưỡng >4, >6, >10). Khi tìm được mục catalog, BSR so **bằng đúng tuyệt đối** (float `!=`) đường kính chóp, đường kính cổ (khi version > 10) và chiều dài với giá trị lưu trong dự án. Lệch thì ghi cảnh báo "has changed in catalog since the project was saved" và nạp tiếp. Cùng kiểu so sánh lặp cho implant phụ, abutment (đường kính, góc, chiều dài) và pin (đường kính, chiều dài tay cầm, chiều dài): tổng 12 phép so trong thân hàm.

Không phải quy tắc hoàn toàn mới: `R-21_p3_and_hidden_fun_l3.md` đã ghi cùng cơ chế cho `data::CScanbody` (`0x140d477b0`). R-26 bổ sung phía `CImplant`.

### 2.2 Drill kit (gap R-26-02)
- `0x1407ebe50`: khi trạng thái tại `+0x130` là 4 hoặc 6, chưa chọn kit thì thử khôi phục, không được thì báo "No drill kit selected!". Kit không tương thích mọi implant thì hỏi có tiếp tục không.
- `0x1407d4410`: kit đã lưu không còn thì cảnh báo và dùng kit hiện tại.
- `0x1400be8f0`: chuỗi cho thấy hộp thoại implant không mở khi gói vendor của kit hiện tại chưa tải (đọc qua digest).

### 2.3 Cấu hình kiểm implant
`0x1405e86f0` lưu nhóm `ImplantValidation`: Distance, Angle, AngleCheckDistance, NerveDistance, GuideTubeCollisionAllowance và các cờ bật/tắt (góc tối đa, khoảng cách implant, khoảng cách thần kinh, cảnh báo drill kit, guide tube). `0x1405e8c40` lưu cờ kiểm độ sâu khoan riêng cho chế độ thường và nâng cao; vào nâng cao thì bật lại các check. Giá trị mặc định của các khoảng cách không nằm trong hai hàm này.

### 2.4 Quy tắc nhỏ khác (không lập gap)
| Địa chỉ | Hành vi |
|---|---|
| `0x1406dc050` | Tối đa 32 scanbody; đủ thì báo và không mở dialog |
| `0x1400b0d70` | Vendor scanbody bị khóa thì thay scanbody hiện tại (chuỗi) |
| `0x140b25f60` | `GuideWindows::addWindow` từ chối vị trí không hợp lệ, trả -1 |
| `0x1408d22f0` | Teeth chain cần >= 2 răng cùng hàm; `cadTeethChainSpacing` mặc định 0.0 |
| `0x140337ca0` | Không thấy foramen: hỏi chú thích tay, hoặc người dùng báo đó là hàm trên |
| `0x1400c08f0` | Căn theo implant có sẵn bị chặn khi không có implant hiện, đang chỉnh panoramic, đang thêm implant hoặc chọn nhiều răng |
| `0x140565c00` | `RunSTLDentateModelAlignmentAutomatically` mặc định true |
| `0x1410330c0` | Căn STL bằng model `STL_alignment_fine_stage_with_classification`; thiếu model thì báo lỗi |
| `0x1402f3920`, `0x1402f3970` | `t3d::agl::CHann`: x=u/w trong (-1,1) trả cos^2(pi*x/2), ngoài trả 0 (L3) |
| `0x140aa5e30` | `CDentalCurve`: tham số t kẹp trong [0.0001, 0.9999] theo nhánh đọc được |
| `0x140bacf40` | ICP: khi cờ tự động bật, ngưỡng cặp điểm = max(dz, min(dx,dy))/1.5 của bbox. Bổ sung cho R_B mục 1.4 (trường +0x100) |

## 3. Đối chiếu OSS và ImplantVN
| Chủ đề | OSS đã đọc | ImplantVN | Kết luận |
|---|---|---|---|
| Lệch catalog khi mở lại | `dentistry-implant-planner/dentistry/implants.py` (`known_size` chỉ để thông tin); `DentCraft/crates/dentcraft-case/src/case.rs` (chỉ chặn version mới hơn) | `ivn/multi_implant.py:from_plan` so 1e-6 và raise, nhưng chỉ khi truyền `catalog_item`; `ivn/safety_link.py:351` không truyền | Lấy quy tắc BSR (cảnh báo từng trường), dùng dung sai 1e-6 sẵn có |
| Tương thích drill kit | Tìm `drill kit` trong `opensource/` (.py/.rs/.ts): không thấy | `ivn/guide.py:DrillKitSpec` chỉ có chiều dài mũi và chóp, không có danh sách implant tương thích | BSR thắng; cần dữ liệu tương thích trong catalog, có nhãn nguồn |
| Cấu hình check implant | `dentistry-implant-planner/dentistry/plan_safety.py` (margin cố định 2.0/1.5/3.0 mm) | `ivn/multi_implant.py` bắt buộc truyền ngưỡng | Giữ IVN; không đưa ngưỡng ngầm từ OSS |

## 4. Giới hạn
- Chưa chạy binary BSR, không probe, không benchmark, không Slicer, không ca mẫu, chưa nghiệm thu lâm sàng.
- Chưa mở `x/tools/output/` và cấu hình XML trong archive cho đợt này; archive chỉ dùng để lấy hằng số `.rdata`.
- Không sửa `ivn/`, `slicer/`, tracker. Bốn TRACKER_IDS đã ở DECODED_L3 từ R-09; đợt này không đổi trạng thái.
