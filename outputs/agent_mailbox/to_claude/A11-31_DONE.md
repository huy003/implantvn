# A11-31 · Bàn giao kỹ thuật, chờ kiểm chéo độc lập và Lead
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/{K1_dicom_dossier,K9_prosthetic_mesh_dossier}.md, x/tech/functions.sqlite BSP!0x140783ea0, 0x141219610/0x1412196e0/0x141219c20/0x14121a340, CAD!0x180105200/0x180106b10/0x180108510/0x180cac380, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml (Position Crowns).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/{margin.rs,crown.rs,contacts.rs} @70882f9 và Slicer-FSP/Modules/OralSurgModuleHome/OralSurgModuleHome.py. Nguồn và MIT trong THIRD_PARTY.md.
BSR_VS_OSS: Giữ ưu tiên đối hàm, dời 0,005 mm hoặc co 0,995 theo trục gần–xa (mặc định X), tối đa 1000 vòng. Dùng khoảng cách có dấu hai chiều và chia tam giác IVN thay Bullet, phát hiện bao trọn. Bổ sung sàn vật liệu và required_thickness DentCraft, kiểm hướng mặt, từ chối khi chưa loại trừ va chạm.
Gọi analyze_crown_contacts với collision_settings để trả đề xuất ESTIMATED. Cần vỏ kín và mẫu thành trong cố định. Thiếu dữ liệu này giữ phân tích tĩnh. Không tự đổi pose đã duyệt.
TRACKER_IDS: BSR-COLLISION, OSS-DENTCRAFT. Cập nhật ported_to, giữ DECODED_L3 cho phạm vi rộng hơn (Cut/Merge, biến dạng cục bộ, BVH chưa port).
GENERALIZATION: 16 test mới gồm hai trục co và pose nghiêng, giao mặt không có đỉnh bên trong, răng bị bao trọn, mặt đảo, sàn vật liệu, thiếu spacing, RLE hỏng, JPEG-LS giả lập, đỉnh trùng. Không nới G1–G3.
| Phantom | Giải tích | Đo được |
|---|---:|---:|
| Trụ có vai, click đỉnh | r=5, z=3 mm | sai số lớn nhất < 1e-10 mm, 144 đỉnh cả BSR và DentCraft |
| Mão hộp lấn 0,1 mm một bên | dời 0,1 mm | 20 bước, kể cả pose nghiêng |
| Kẹp hai bên, rộng 10 mm, mỗi bên lấn 0,1 mm | 10 × 0,995^5 mm | 9,75248753 mm |
| Tại bờ, trên thành và mặt nhai sau ramp | 0,4 / 1 / 2 mm | 0,4 / 1 / 2 mm |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 PASS real_lower và real_upper. DICOM gốc 450 và 262 lát khớp dữ liệu và affine bundle. Trên mỗi ca, nén lại ROI 3×128×128, đảo thứ tự và rescale từng lát. Tắt handler pydicom trong bench để buộc SimpleITK/GDCM đọc JPEG2000 lossless và RLE, sai số voxel tối đa 0, affine giữ nguyên.
PLY và OBJ khớp toàn bộ đỉnh/mặt trên 4 IOS. Chế độ lưu thô strict=False cảnh báo và giữ 4/4/5/0 mặt suy biến. Chế độ ghi mặc định từ chối mặt suy biến.
ESTIMATED trên ROI IOS thật với 12 điểm điều khiển, vòng 132/88 đỉnh. Bundle thiếu mão đã đặt. Dùng bao lồi hai vùng IOS và tạo lấn 0,008 mm, cả hai ca dời 2 bước mode 0, bề dày nhỏ nhất tại mẫu 0,63638/1,72264 mm. Kiểm click đỉnh trên phantom.
PYTHONPATH=$PWD, .venv chung, import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-31/ivn/__init__.py.
Chưa kiểm trên máy trạm Windows hoặc nghiệm thu lâm sàng. Không dùng điều trị.
pytest -q tests/geom/test_dicom_ingest_k1.py tests/test_mesh_io*.py tests/test_margin_line*.py tests/test_crown*.py → 172 passed, 1 skipped, 44 warnings. tests/test_a1131_dicom_crown.py → 16 passed.
python -m pytest -q -n 6 --dist loadfile tests slicer/ImplantVN/tests --tb=short --durations=5 → 3335 passed, 41 skipped, 5 xfailed, 48 warnings in 735.99s. Cảnh báo gồm 44 pydicom và 4 lưới suy biến trong contract.
check_portability.py → OK (0 vi phạm). check_wp_gate.py --wp A11-31 --base main → OK.
