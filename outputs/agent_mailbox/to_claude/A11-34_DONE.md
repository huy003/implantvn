# A11-34 · M1–M6 · Chờ AUDIT-34 và Lead
TRACKER_IDS: BSR-COLLISION OSS-DENTCRAFT
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_G_prosthetic_L3.md và R_G2_crown_bottom_L3.md, x/kb/exhaust/shards/R-25_codex4_named_and_topFUN.jsonl, x/tech/functions.sqlite BSP_CAD.dll!0x180105200/0x180106b10/0x180108510/0x180049e00/0x180042f90/0x18004ae70/0x1800ffd40/0x180197f30/0x180cac380, x/tools/output/inventory/unique_binaries.csv, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml (Position Crowns).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/{contacts,crown,margin}.rs và dentcraft-mesh/src/bvh.rs @70882f9. MIT đã ghi trong THIRD_PARTY.md. Không thêm dependency hoặc dữ liệu.
BSR_VS_OSS: Duy trì ưu tiên đối hàm, bước 0,005 mm, co 0,995 dọc trục gần–xa theo R-08. BVH NumPy theo thứ tự KD, giao tam giác cắt ngang, số quấn từng thành phần hai chiều, quay về kiểm độ xuyên khi mơ hồ. Giữ nguyên ngưỡng G1–G3.
Đáy cố định theo hướng trộn của Merge và smoothstep DentCraft. Không triển khai boolean Cut/Merge của Carve. Khi có profile, khóa tới mức cao nhất của bờ và kiểm khe trước/sau. Nếu chỉ có mẫu thành trong, ước tính cổ từ mức thấp nhất khi đủ 3 điểm không thẳng hàng. Mẫu thưa giới hạn dịch toàn vỏ theo max_margin_gap_mm.
Giới hạn thuật toán cho phép cấu hình gồm dời và biến dạng đỉnh 1 mm (DentCraft max_move) và co 10% (IVN, giới hạn tương đối cho mão nhỏ). Kết quả ESTIMATED ghi tổng bước dời, phần co và dời đỉnh lớn nhất.
Mép nhai dùng độ cao so với chóp trụ để đề xuất vòng. PLY nhị phân chỉ nhận thêm một LF hoặc CRLF. STL cùng kiểm diện tích. Khi hòa, lấy yêu cầu thành dày nhất và giữ khoảng cách nhỏ nhất.
GENERALIZATION: tests/test_a1134_crown.py 16 passed. Probe riêng 500 cặp hộp xoay seed 34 khớp SAT (244 giao, 256 rời), cặp AABB trùng vét cạn.
| Phantom | Đáp án | Đo |
|---|---|---|
| Dời mặt nhai 3 pose × có/thiếu profile | 0,100 mm, bờ đứng yên | 0,100 mm, bờ lệch 0 mm |
| Kẹp 1 bước / kẹp 80% | co 0,5% / từ chối | 0,5% / CrownError |
| Mẫu cách đều 1,5 mm, sàn 1 và 2 mm | thiếu bề dày | thiếu ở cả hai cách đặt sàn và 10 hoán vị mỗi cách |
| Mép nhai 3 pose, nhiễu 0,02 mm | về vai z=3 | sai lệch lớn nhất 0,071 mm, click trực tiếp vai nhiễu bị từ chối do đỉnh lặp |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer trên real_lower và real_upper. Mỗi ca 2 IOS round-trip PLY+LF khớp, giữ cảnh báo suy biến. STL ROI hợp lệ qua strict, thêm 1 mặt suy biến bị từ chối. Click một điểm trên khối phân đoạn cả hai ca từ chối do thiếu gờ vai liên tục.
M1: PythonSlicer, ROI 41³ quanh cực đại EDT mask răng, thành phần trung tâm đóng lỗ, marching tets, bản sao xoay π chạm 0,008 mm theo hướng chuẩn hóa (0,21 / 0,31 / 1). Sáu mẫu cách tâm 0,1 mm. Đo _overlaps sau khi dựng chỉ mục, trước 1 lượt ở 376c827, sau lấy trung vị 3 lượt.
Benchmark M1 real_lower 76.560 mặt mỗi lưới, _overlaps 22,479 → 0,00691 s. Bộ giải 0,612 s, modes (0,0), dời tối đa 0,010 mm, 18.208 đỉnh kiểm vùng đáy giữ nguyên, thành mẫu tối thiểu 3,962 mm.
Benchmark M1 real_upper 67.628 mặt mỗi lưới, _overlaps 2,815 → 0,00511 s. Bộ giải 0,511 s, modes (0,0), dời tối đa 0,010 mm, 12.189 đỉnh kiểm vùng đáy giữ nguyên, thành mẫu tối thiểu 4,502 mm.
Thời gian trên đo sau khi pytest kết thúc. Khi chạy cùng 4 worker, trung vị _overlaps 0,071/0,013 s và bộ giải 1,87/3,40 s. Đây là kiểm tra tiếp xúc có kiểm soát trên hình học phân đoạn, không phải khớp cắn gốc.
Python venv chung và PythonSlicer đều import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-34/ivn/__init__.py.
pytest -q tests/test_a1131_dicom_crown.py tests/test_audit_a1131.py tests/test_crown_eval.py tests/test_margin_line.py tests/test_mesh_io.py → 108 passed. Đã gỡ 5 xfail, giữ nguyên assertion.
python -m pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3490 passed, 43 skipped, 54 warnings in 1443.79s (0:24:03).
python3 scripts/check_portability.py → OK, 0 violations. python3 scripts/check_wp_gate.py --wp A11-34 --base main → OK.
Chỉ kiểm kỹ thuật backend macOS, chưa chạy GUI, Windows hay nghiệm thu lâm sàng.
