# K3R — independent audit (Sonnet) — VERDICT: PASS
Phạm vi: git diff main...wp/K3 (guide.py, mesh_io.write_stl_binary, K3.md, test_guide.py). Không sửa code.
Test: test_guide.py 21 pass; test_mesh_io.py 27 pass; check_portability guide.py+mesh_io.py: 0 violation.
Xác minh: ImplantPlan apex = platform + axis*length (model.py:250); sleeve ở -axis (coronal): bottom z=-3, top -7, ref -8.5 (trục z); trục xiên (1,2,2)/3 + tịnh tiến 1e4: |ref-P| = 8.5 (sai 9e-13); tip_point = platform+(L+tip)*axis (qua apex đúng hướng).
Độ sâu: 10+3+4+1.5+0.5 = 19.0 từng thành phần đúng. Mũi: 19.0 chọn; 19.0-1e-9 chọn (spare -1e-9); 19.0-1.1e-9 no_fit; danh sách không sắp xếp -> chọn ngắn nhất đủ; không danh sách -> no_list.
Khoảng cách có dấu (sleeve 2/4/h3, lip 6/1): cạnh 2.5, nắp 1.0, góc sqrt(10), trong thân -0.5, mép lip 0, ngoài lip 1.0, mặt dưới 1.0 — đều khớp giải tích. Sleeve coi là ĐẶC (điểm trong lỗ = -1.5): được ghi rõ trong docstring + K3.md, nhất quán với test, bảo thủ.
Chỉ đỉnh: lower_bound=None (tam giác 100mm cắt sleeve giữa hai đỉnh, min_signed=47 nhưng thật -1.5) — đúng, không kết luận an toàn. Có faces: lower_bound -26.5 <= thật -1.5 <= min_signed -1.5; random 40 tam giác: lower <= dense-sample min <= min_signed. Cận dưới hợp lệ nhưng LỎNG khi tam giác rất lớn (subdivisions=4).
STL: 84+50*192 = 9684 byte đúng; header 80 byte "RESEARCH ONLY - NOT FOR CLINICAL USE | K3 sleeve"; load_mesh đọc lại 192 mặt, check_mesh ok (manifold, 0 suy biến). Thể tích mesh khớp công thức.
Fail closed: NaN/Inf/bool/âm/0/str/None cho kích thước; outer<=inner; lip<=outer; danh sách mũi rỗng/NaN/bool/str/0; segments<3/bool; subdivisions<1/bool/float; placement không đúng kiểu — đều GuideError.
K3.md: đủ 7 mục nghiệm thu; địa chỉ BSR là chuỗi/RTTI mô tả bằng lời, không chép pseudocode hay giá trị số mặc định; không có kích thước mặc định trong code.
Phát hiện (đều THẤP, không chặn):
1. [Thấp] Dung sai 1e-9 cho phép chọn mũi ngắn hơn cần tới 1e-9 (spare_mm âm -1e-9). Tái hiện: DrillKitSpec(0.5,(19.0-1e-9,)) với plan L=10, sleeve(3,5,4,off3,lip 7/1.5). Chấp nhận được (số học float) nhưng nên ghi vào docs hoặc kẹp spare>=0.
2. [Thấp] lower_bound_mm với faces rất lỏng khi tam giác lớn so với sleeve (-26.5 vs -1.5); an toàn, chỉ kém hữu ích; user nên tăng subdivisions.
3. [Thông tin] Trích dẫn Tahmaseb 2018 COIR không tra cứu được ngoại tuyến; tên tác giả/tạp chí hợp lý nhưng cần người xác minh DOI.
Probe: /private/tmp/claude-501/s/165320201330/scratchpad/k3_audit/{p,q}.py
