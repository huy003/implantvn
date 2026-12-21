# XF-02 · Ống IAN · sửa vòng 17 · chờ kiểm chéo độc lập
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K2_canal_dossier.md, x/tech/functions.sqlite (địa chỉ BP!140a97ae0, 140dcd930), x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_CNNRuntime_models_models.xml, 01_Original_Archive-004.7z (danh mục wizard.xml, models.xml). Công thức theo DEEP-B12A §§1–3,8 và verified_L3.json.
OSS_READ: ~/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/archCurve.ts:10–38, SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:441–470, dentistry-implant-planner/dentistry/plan_safety.py:23–38.
BSR_VS_OSS: Dùng điểm phản xạ và bốn chế độ lấy mẫu BP thay cho lặp đầu mút của Viewer. Giữ mask song phương, EDT/Dijkstra, kiểm trong mask và trung vị EDT thay bộ dò độc quyền. Giữ centripetal α=0,5 và bounded_polyline ≤0,01 mm cho đo bảo thủ K2/K17.
GENERALIZATION: Cung R20 hai vị trí, ngưỡng nghiêm ngặt và nextafter, đỉnh quai giữa trạm, n=2/3/4, 157×64, hai ống, khóa, thay đổi MRML ngoài UI, lịch sử CAD, autosave và hàm trên.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1. Slicer 5.8 Qt/MRML real_lower Bước 3→7 PASS 2 IAN, khóa theo bên, dùng lại đúng ô, ẩn vẫn đo, D=6→R=3, undo/redo, ô 0/1 điểm UNKNOWN, 2 trụ mô phỏng va chạm đều bị phát hiện. Đổi sang real_upper PASS 0 ống, ẩn panel, không chặn duyệt. Vòng 17 dùng Slicer --no-main-window --python-script thay launcher PythonSlicer.
BP!140a8dda0/140a8e000/140a8ec20 → session_state.py:142–179,460–492 và canal_panel.py:563–647. 19 ô 0x709+i, bảo vệ khóa khi sửa và phát lại.
BP!140338590/140a906f0 → canal_step.py:97–120. Preset bsr_observed BP!140a921a0 R=1,25 mm, D=0,1–50 bước 0,1 mm, min(2,5,R) chỉ cho AI.
LIT_THRESHOLDS #1b,#6 · Mốc quai đã đo 2 mm, cảnh báo khi chưa rõ 4–5 mm, DOI 10.1902/jop.2006.060197 và 10.1111/j.1600-0501.2011.02261.x. Giữ evaluate_anterior_loop_safety_zone và yêu cầu bác sĩ xác nhận.
BP!140dcceb0/140dcd930 → ivn/canal.py:238 và canal_panel.py:227. Giữ đỉnh quai, chia bổ sung dây vượt 10 mm. Trích IAN song phương tại ivn/canal.py:3694, ai_anatomy_extractors.py chỉ tái xuất IAN và giữ phần xoang.
BP!140730e80/1401f57a0/140a97ae0/140aa4300/140aa2fc0/14071c5c0/140aa34c0/140a913b0/140a93020/140a951b0 → ivn/canal.py:442–524. R31-01 dùng bsr_sample("validator"), bsr_sampled_points giữ clip làm mốc cũ V2-11.
Ngoài danh sách: implant_edit.py:1011 chuyển từng đường vào safety_link, lấy min và OR, thiếu một phép đo trả UNKNOWN. session_adapter.py:336,1028 lưu và khôi phục mọi ống. ivn/session_autosave.py:221 nhận thay đổi ống phụ. Thư này theo check_wp_gate.
| Phantom | Đáp án giải tích | Đo được |
|---|---|---|
| Cung R20 | dây ≤10, độ võng <1 mm | 9,947595 và 0,628337 mm |
| dP/du | (a+2bu+3cu²)/2 | lệch sai phân trung tâm tối đa 6,28e-10 |
| 157×64 so slot 12 | x=2u²−u³, u=1/64 | lệch tối đa 4,27e-14 mm, mốc clip 4,643554e-6 mm |
| Hai ống, dự phòng 0,2 mm | 2,5−1−2=−0,5 mm | −0,5 mm, hiệu dụng −0,7 mm, va chạm |
| Hai trụ và hai ống, đảo thứ tự | 2,5 và 4,5 trừ 3,2 mm | −0,7 và 1,3 mm. Thêm mask cắt trục cho −0,7 và −0,2 mm |
| Đường thẳng dài 6,01 mm | trạm cuối cách trạm 6 mm đúng 0,01 mm | sai lệch ≤1e-12 mm |
P0-1 · Sửa thêm multi_implant_step.py:417 để đo từng ống trên từng trụ, lấy min, OR va chạm, giữ vi phạm mask cả khi UNKNOWN. P0-2 · canal_panel.py:366,970 và thêm case_qc_dashboard.py:2062, main_shell.py:2658 để QC và RealFacts đọc ô ít điểm nhất.
P0-3 · canal_panel.py:1081,1097,1372 tra bên đích, chặn khóa/ẩn hoặc nhiều ô cùng bên. P2-1 · :432,791 đồng bộ R với miền D/2 và quyền sửa.
P2-2 · canal_panel.py:227 bảo vệ cạnh 0, gộp đỉnh cách nút <0,001 mm, ivn/canal.py:256 từ chối ống khép kín. P2-3 · ivn/canal.py:3338 CubicSpline theo chiều dài cung để tránh đảo hướng do nút cách không đều, giữ BP!140a97ae0 cho đối chiếu.
P1-1 · tests/test_xf02_canal_multi_rdp.py:229–376 thêm 7 test. PYTHONUTF8=1 .venv chung, ivn.__file__=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/ivn/__init__.py. pytest -q -n 2 -p no:cacheprovider 25 file liên quan 1052 passed, 2 skipped (thiếu vtk trong venv), gồm 26 test XF-02.
Dừng lượt toàn kho sau 417 passed. Chạy riêng 10 test trên 5feb871b và bản cuối đều 3 passed, 7 failed cùng tên. Hai lỗi busy UI đa trụ do mock thiếu demo_bundle tại multi_implant_panel.py:1060, các lỗi khác ở kiểm AST panel, máng, PCA nướu, hủy VNS. Chưa kiểm Windows hay nghiệm thu lâm sàng. Giữ G1–G3/ReviewGraph.
