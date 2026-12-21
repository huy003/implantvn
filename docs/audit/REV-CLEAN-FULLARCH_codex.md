**P2** — Copilot vẫn hiển thị **37 engine QC** khi cập nhật trạng thái, trong khi danh mục và tổng trạng thái chỉ có **26**. Bộ lọc engine cũng vẫn cho chọn **Đăng ký CBCT–IOS & Cung hàm FDI** dù mục này đã mất engine duy nhất. Thẻ đăng ký trong tổng quan ca vẫn tồn tại. [copilot_panel.py:2198](/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/CLEAN-FULLARCH/slicer/ImplantVN/ImplantVNLib/ui/copilot_panel.py:2198), [copilot_panel.py:1865](/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/CLEAN-FULLARCH/slicer/ImplantVN/ImplantVNLib/ui/copilot_panel.py:1865)

**P3** — Còn mã lý do của các QC đã xoá trong bảng nhãn UI và tên module trong ba docstring test. Các tham chiếu này không phát sinh `ImportError`. [copilot_panel.py:159](/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/CLEAN-FULLARCH/slicer/ImplantVN/ImplantVNLib/ui/copilot_panel.py:159), [multi_implant_panel.py:338](/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/CLEAN-FULLARCH/slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py:338), [test_s3_wire…py:3](/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/CLEAN-FULLARCH/tests/test_s3_wire_6_stackable_guide_fit_ui.py:3), [test_v2_173…py:30](/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/CLEAN-FULLARCH/tests/test_v2_173_xa_main_w16_p0_qc_and_mesh_ops_hotfix.py:30), [test_wave20_clinical…py:6](/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/CLEAN-FULLARCH/tests/test_wave20_clinical_p1_abutment_stackable_sinus_gate.py:6)

Không thấy P0/P1, import treo, mục CMake hay preset trỏ tới file đã xoá. Đối chiếu các hàm của 12 module bị xoá và 11 adapter với caller ở `main` và `HEAD` không thấy luồng một răng mất phụ thuộc. Đăng ký dual-scan trong `reg_auto` và QC chốt của máng thường trong `guide_export_step` vẫn có triển khai riêng. Kiểm tra tĩnh, chưa chạy pytest hay Slicer.

**82 hunk trong 11 file test sửa**. Số dưới đây là dòng neo phía `HEAD` trong `git diff -U0`.

| File test | Dòng và kết luận |
|---|---|
| `test_hotfix_live_gui_doctor_qa.py` | 428, 436 đổi fixture sang MUA. Giữ assertion vòng đời nhãn. |
| `test_s2_1_multi_implant_allonx_ui.py` | 62, 872, 875, 882, 898, 900, 903, 906 bỏ Locator và cập nhật đầu vào, đầu ra worker. 993 bỏ kiểm cantilever. 1013, 1031, 1036 giữ kiểm kết quả cũ và mới với MUA. |
| `test_s2_3_dashboard_and_session_roundtrip.py` | 685 chuyển fixture `FAIL` từ Bar sang MUA. Giữ assertion dashboard. |
| `test_s3_ux_14_doctor_polish.py` | 334 đổi fixture sang MUA. Giữ assertion cuộn tới kết quả. |
| `test_s3_ux_4_copilot_panel.py` | 347, 350, 395, 401, 429, 433, 438, 651, 672, 679, 686, 690, 716, 726, 1038, 1082, 1127, 1134 cập nhật số đếm hoặc chuỗi theo số đếm. 422, 426, 462, 464, 659, 857, 889, 892, 905, 915 thay hoặc bỏ fixture của QC đã xoá, giữ kiểm trạng thái, bằng chứng và lọc nội dung. |
| `test_s3_wire_6_stackable_guide_fit_ui.py` | 31, 559, 568, 569, 609, 611, 612, 616, 626, 629, 647, 663, 799, 807, 810 bỏ phần Stackable và giảm số form tương ứng. Giữ kiểm Lab Offset. |
| `test_v2_173_xa_main_w16_p0_qc_and_mesh_ops_hotfix.py` | 96, 134, 246, 262, 266, 637, 909, 1040, 1042, 1253 bỏ phần Mucosa và cập nhật số file kiểm AST. Giữ các assertion còn lại. |
| `test_wave19_p0_zygomatic_and_bone_reduction.py` | 37, 41, 126 bỏ phần gò má. Giữ kiểm hạ xương. |
| `test_wave20_clinical_p1_abutment_stackable_sinus_gate.py` | 43, 47, 220 bỏ phần Stackable. Giữ kiểm abutment và xoang. |
| `test_wave20_geom_p1_metal_locator_socket_mesh.py` | 30, 55, 187 bỏ phần Locator. Giữ kiểm kim loại, socket và mesh. |
| `test_wave20_p2_geom_hardening.py` | 26, 34, 39, 230 bỏ phần Pickup. Giữ kiểm print model và tưới rửa. |

19 file test xoá trọn đều kiểm module hoặc adapter bị xoá. Không thấy assertion hành vi nào của module giữ lại bị nới.

VERDICT: PASS_WITH_NOTES