# V2-12 · Gợi ý vị trí và tương tác · team/V2-12 · chờ kiểm chéo độc lập
TRACKER_IDS: R11-AUTOPLAN-CENTERING, R11-AUTOPLAN-INCLINATION, R11-MISSING-TEETH-COUNT, R11-AUTO-IMPLANT-FROM-CT-TEETH, R-21-04, R-22-03, R31-02, R32-01
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_A_{autoplacement_L3,verification}.md, x/tech/functions.sqlite?immutable=1 EXE!141438510,141458510,14145ca80,14145d160,14143d420,14084fc10,1406d5470,1402f15f0,140d4e2d0,1409e05b0 và SP!1406c6b20. x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{CNNRuntime_models_models.xml,ChangeLog.txt}. 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/BlueSkyPlan.exe 7427c8405226 và BlueSkyPlan/Launcher/Splint.exe 8b5bb9fcad06.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ gồm dentistry-implant-planner/dentistry/{ridge.py,arch.py}, DentCraft/crates/{dentcraft-mesh/src/region.rs,dentcraft-design/src/contacts.rs}, Dental-CBCT-Viewer/src/core/{archDetect.ts,volume3DPreset.ts}, ToothSeg/toothseg/toothseg/postprocess_predictions/assign_mincost_tooth_labels.py.
BSR_VS_OSS: Hai tia đo biên voxel của mask trong CBCT_LPS, đối chiếu tâm hai bản xương ở ridge.py. Dùng thứ tự cung của arch.py và nội suy giữa hai nhãn kề. BFS qua cạnh cô lập các lá gần nhau, cos² theo BSR cho trọng số đúng tại tâm và biên. So với MIP và mốc tay, giữ nguyên cung. Cửa sổ chỉ đổi hiển thị MRML.
CXM_EXHAUSTED: sqlite và PE gốc xác nhận 1,4 ở 14279f6c0, 30 và 0,1 ở 14279f918/388. Đã kiểm x/tools/output cùng các tệp OSS trên. Chưa xác minh cờ chọn bảng A/B theo hàm, hệ số Splint +1a0h hoặc hiệu chuẩn trước quét. Giữ cảnh báo, hỏi độ dịch mm tường minh, không đổi thang xám.
R15 UI đặt cờ +2e1 qua 14143b0e0(1). plan_default thêm đối chiếu R11 sau VNS và safety_guard_ok, không thêm ứng viên, giữ G1–G3, ReviewGraph và Section B. Tất cả gợi ý ESTIMATED, draft_ai, bác sĩ xác nhận riêng.
GENERALIZATION: 3 tư thế sống hàm, spacing bất đẳng hướng, sai affine, 0,5 ≤ d < 10 mm, nhãn trống/trùng/ngược/khác hàm, khe liền kề, gain 0,47–2,6, hai lá và đỉnh thắt. Kiểm riêng từng phía biên, không thay dung sai.
| Kiểm synthetic | Đáp án giải tích | Đo được |
|---|---|---|
| Dịch BL và thiếu giao | 0, ±2 mm, không có tâm | khớp, 11 hoặc 0 cặp |
| 420 profile, cửa sổ 10 mm | nhân ma trận trọng số exp và hồi quy trực tiếp | lệch chi phí tối đa 1,91×10⁻¹⁴ |
| Cọ d/R = 0, 1/2, 1 | 1, cos²(π/8), 0 | khớp, W-1 sau ép 0,25 mm đo 1,746592 mm, tự giao bị chặn |
| Hai tam giác chung đỉnh, z = ±10⁻¹² mm hoặc 0 | cùng phía 0, cắt thật 1, chồng đồng phẳng 1 | khớp cả khi đảo thứ tự và giới hạn vùng truy vấn |
| R31 | σ=30 giữ, 29 loại, hòa trục dùng >749 | khớp 1.024/1.024 đường so với vòng lặp vô hướng, 891 có kết quả |

REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 PASS real_lower và real_upper. Pano có trung vị int16 và tâm MIP. Sau 6 lần đổi cửa sổ mỗi ca, kể cả width=0, hash SHA-256 voxel và phép đo bất biến. R11 tại khe tham chiếu có 11/0 cặp, kiểm riêng 5 profile mỗi ca. Cả hai thiếu FDI tin cậy nên giữ trống.
CAD PythonSlicer dùng auto_mesh_index và assert_rigid. Cọ 0,01 mm dịch 233 đỉnh IOS hàm dưới (lưới 0) và 193 đỉnh hàm trên (lưới 1), chỉ trong vùng chọn. Lưới gốc bất biến. Cổng sai số chặn bước 0,38 mm khi dùng preset mặc định.
Mỗi máng có 1 cặp báo chồng hình chiếu ngoài vùng chỉnh trước và sau dùng cọ. Định thức hữu tỉ chứng minh hai đỉnh còn lại cùng phía nghiêm ngặt nên chỉ tiếp xúc tại đỉnh chung. Giữ kiểm tra toàn thân và điều kiện biên cũ.
PythonSlicer PASS máng nháp 0,23 mm trong bộ nhớ, 38.496/49.036 mặt, 88/95 đỉnh dịch, 0 tự giao. Thành nhỏ nhất trước và sau giữ ở 2,63832/2,62205 mm, giới hạn 2,60117 mm. Không xuất STL.
Slicer 5.8.1 Qt/Markups → PanoStepWidget → hiển thị MRML PASS hai ca, thoát 0 sau khi ngắt callback khi dispose (từng thoát 139). Bộ chọn cửa sổ cần display_node truyền vào PanoStepWidget. ImplantVN.py ngoài phạm vi chưa truyền nút này.
.venv chung và PythonSlicer import ivn từ /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-12/ivn/__init__.py. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. check_portability.py → OK, 0 lỗi.
Nhóm liên quan pytest -q -n 2 --dist loadfile gồm 57 test V2-12 và kiểm hồi quy G1–G3, assert_rigid, ReviewGraph. 442 passed, 44 warnings in 103.86s.
pytest -q -n 2 --dist loadfile tests slicer/ImplantVN/tests → 4631 passed, 43 skipped, 2 xfailed, 54 warnings in 1170.61s (0:19:30). check_wp_gate.py --wp V2-12 --base main → OK.
Chưa nghiệm thu lâm sàng hoặc máy trạm Windows. Chờ Lead và kiểm độc lập.
