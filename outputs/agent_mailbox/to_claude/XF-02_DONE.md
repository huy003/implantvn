# XF-02 · Ống IAN · chờ kiểm chéo độc lập
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K2_canal_dossier.md, x/tech/functions.sqlite (địa chỉ BP!140a97ae0, 140dcd930), x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_CNNRuntime_models_models.xml, 01_Original_Archive-004.7z (danh mục wizard.xml, models.xml). Công thức theo DEEP-B12A §§1–3,8 và verified_L3.json.
OSS_READ: ~/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/archCurve.ts:10–38, SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:441–470, dentistry-implant-planner/dentistry/plan_safety.py:23–38.
BSR_VS_OSS: Dùng điểm phản xạ và bốn chế độ lấy mẫu BP thay cho lặp đầu mút của Viewer. Giữ mask song phương, EDT/Dijkstra, kiểm trong mask và trung vị EDT thay bộ dò độc quyền. Giữ centripetal α=0,5 và bounded_polyline ≤0,01 mm cho đo bảo thủ K2/K17.
GENERALIZATION: Cung R20 hai vị trí, ngưỡng nghiêm ngặt và nextafter, đỉnh quai giữa trạm, n=2/3/4, 157×64, hai ống, khóa, thay đổi MRML ngoài UI, lịch sử CAD, autosave và hàm trên.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1. Slicer 5.8 Qt/MRML real_lower Bước 3→7 PASS 2 IAN, khóa, ẩn vẫn đo, D=6→R=3, undo/redo, thêm/xóa. Đổi sang real_upper PASS 0 ống, ẩn panel, không chặn duyệt. PythonSlicer 3.9.10 (python-real với môi trường launcher do lỗi executable) PASS cả hai.
BP!140a8dda0/140a8e000/140a8ec20 → session_state.py:142–179,460–492 và canal_panel.py:549–628. 19 ô 0x709+i, bảo vệ khóa khi sửa và phát lại.
BP!140338590/140a906f0 → canal_step.py:97–120. Preset bsr_observed BP!140a921a0 R=1,25 mm, D=0,1–50 bước 0,1 mm, min(2,5,R) chỉ cho AI.
LIT_THRESHOLDS #1b,#6 · Mốc quai đã đo 2 mm, cảnh báo khi chưa rõ 4–5 mm, DOI 10.1902/jop.2006.060197 và 10.1111/j.1600-0501.2011.02261.x. Giữ evaluate_anterior_loop_safety_zone và yêu cầu bác sĩ xác nhận.
BP!140dcceb0/140dcd930 → ivn/canal.py:237 và canal_panel.py:227. Giữ đỉnh quai, chia bổ sung dây vượt 10 mm. Trích IAN song phương tại ivn/canal.py:3689, ai_anatomy_extractors.py chỉ tái xuất IAN và giữ phần xoang.
BP!140730e80/1401f57a0/140a97ae0/140aa4300/140aa2fc0/14071c5c0/140aa34c0/140a913b0/140a93020/140a951b0 → ivn/canal.py:437–519. R31-01 dùng bsr_sample("validator"), bsr_sampled_points giữ clip làm mốc cũ V2-11.
Ngoài danh sách: implant_edit.py:1011 chuyển từng đường vào safety_link, lấy min và OR, thiếu một phép đo trả UNKNOWN. session_adapter.py:336,1028 lưu và khôi phục mọi ống. ivn/session_autosave.py:221 nhận thay đổi ống phụ. Thư này theo check_wp_gate.
| Phantom | Đáp án giải tích | Đo được |
|---|---|---|
| Cung R20 | dây ≤10, độ võng <1 mm | 9,947595 và 0,628337 mm |
| dP/du | (a+2bu+3cu²)/2 | lệch sai phân trung tâm tối đa 6,28e-10 |
| 157×64 so slot 12 | x=2u²−u³, u=1/64 | lệch tối đa 4,27e-14 mm, mốc clip 4,643554e-6 mm |
| Hai ống, dự phòng 0,2 mm | 2,5−1−2=−0,5 mm | −0,5 mm, hiệu dụng −0,7 mm, va chạm |
PYTHONUTF8=1 .venv chung, ivn.__file__=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/ivn/__init__.py. pytest -q -n 2 -p no:cacheprovider nhóm liên quan 1029 passed, 2 skipped (thiếu vtk trong venv), gồm 19 test XF-02.
Lượt mở rộng trước sửa dừng sớm. Chạy lại 10 lỗi trên 5feb871b và bản cuối đều 3 passed, 7 failed cùng tên (UI đa trụ, máng, PCA nướu, hủy VNS). Chưa chạy toàn repo, Windows hoặc nghiệm thu lâm sàng. Không đổi G1–G3/ReviewGraph.
