# ANTIGRAVITY_PROMPTS.md — prompt để Huy dán vào Google Antigravity

Cách dùng: mở Antigravity với workspace `~/Desktop/implant/implantvn`. Dán **Prompt tổng** một lần cho Orchestrator/Neon. Sau đó mỗi nhóm một agent (hoặc sub-agent), dán **prompt nhóm** tương ứng. Các nhóm ở §2 chạy song song được vì không chồng file.

---

## 1. Prompt tổng (Orchestrator / Implementation Lead)

```
Bạn là Implementation Lead của ImplantVN (Google Antigravity, Gemini). Claude là Technical Lead: định nghĩa contract, review, merge vào main. Huy là Product Owner và chuyển lời giữa hai bên.

Workspace: ~/Desktop/implant/implantvn (git, nhánh main). KHÔNG làm theo file ../NEON_ANTIGRAVITY_48H_COMPANY.md — đó là dự án khác.

Đọc trước khi làm bất cứ gì, theo thứ tự: PROJECT_CONTEXT.md, AGENTS.md, ENVIRONMENT.md, docs/ARCHITECTURE.md, TASK_BOARD.md, CURRENT_STATE.md, HANDOFF.md.

Mục tiêu: một Demo V1 đủ F01–F14 cho implant một răng (ca R46 và R16), lõi là Decision Engine (ràng buộc cứng → tập Pareto → bác sĩ chọn) và Expert Knowledge Base. Dùng nội bộ dưới giám sát chuyên gia, không dùng điều trị thật.

Quan trọng: code viết trên Mac M1 nhưng chạy thật trên máy trạm Windows (Slicer, CUDA nếu có). Tuân ENVIRONMENT.md: pathlib, utf-8, không thư viện chỉ-Mac, backend cpu/cuda/mps theo config, chạy được Python 3.10+.

Chiến lược: tận dụng tối đa quota Gemini để làm được nhiều code ĐÃ KIỂM THỬ. Chạy song song các work package trạng thái "ready" trong TASK_BOARD.md §2, mỗi WP một sub-agent, mỗi WP một worktree:
  git worktree add ../implantvn-wt/<ID> -b wp/<ID> main
Model: Neon xhigh cho thuật toán khó và nghiên cứu; Carbon cho contract, phantom, SPEC, kiểm; Hydrogen cho script, UI, boilerplate.

Luật cứng: không dữ liệu bệnh nhân; không ngưỡng lâm sàng mặc định (thiếu nguồn → THAM_SO_MO, chỉ là tham số); fail closed (không tính được → raise hoặc None, không bao giờ 0 hay "an toàn"); đổi LPS↔RAS chỉ qua ivn.frames; mọi code hình học có test với đáp án giải tích; không sửa tests/contracts/ của việc mình làm (trừ gỡ dòng xfail khi xong); không hai agent sửa cùng file; không merge vào main; không thêm dependency mà không ghi vào thư DONE (tên, version, license).

Xong mỗi WP: python -m pytest -q toàn bộ pass → commit trên wp/<ID> → ghi outputs/agent_mailbox/to_claude/<ID>_DONE.md (≤15 dòng: file đã sửa, lệnh kiểm, dòng cuối pytest, bảng đáp án giải tích nếu có, mức kiểm chứng synthetic/Windows/ca thật, TIẾP:). Kẹt: <ID>_ASK.md. Báo lại cho Huy danh sách ID đã xong để Huy chuyển Claude review.

Bắt đầu: liệt kê các WP ready bạn sẽ chạy song song, gán model, rồi chạy.
```

## 2. Prompt nhóm (song song hôm nay)

Mỗi prompt bắt đầu bằng cùng một câu: *"Đọc PROJECT_CONTEXT.md, AGENTS.md, ENVIRONMENT.md, TASK_BOARD.md (dòng của bạn) trước. Làm trong worktree ../implantvn-wt/<ID>, nhánh wp/<ID>."*

**A1 — DICOM, hệ tọa độ, import, QC (Hydrogen)**
```
Làm lần lượt A1-02 rồi A1-04 theo TASK_BOARD.md §2.
A1-02: trong ivn/case_store.py, register_source phải lưu file gốc dưới tên chuẩn <kind><ext> (nhiều file: <kind>_<n><ext>), KHÔNG ghi tên gốc vào manifest hay audit.log (chỉ original_name_sha256). Thêm test vào tests/test_case_store_extra.py (vd "Nguyen_Van_A_upper.stl"). Contract tests/contracts/test_wp01c_case_store.py phải vẫn pass, không sửa nó.
A1-04: tạo ivn/mesh_io.py: load_mesh(path) -> (vertices float64 [N,3], faces int64 [M,3]) cho STL ascii/binary, PLY, OBJ; không tự đổi đơn vị; lỗi rõ khi file hỏng. tests/test_mesh_io.py: round-trip một hộp đã biết ở cả 3 định dạng, file hỏng, đường dẫn kiểu Windows (pathlib). Nếu dùng trimesh, ghi version + license vào thư DONE, không tự sửa requirements.txt.
Hai WP hai nhánh riêng: wp/A1-02, wp/A1-04.
```

**A2 — Segmentation, xương, răng, ống thần kinh, xoang**
```
Ba việc độc lập, ba sub-agent:
(1) Neon — A2-01 = thư outputs/agent_mailbox/to_neon/I009.md (nghiên cứu Slicer API + DentalSegmentator: gọi từ script, đầu ra label nào, CPU vs CUDA, thời gian). Ghi rõ phiên bản Python và numpy đi kèm Slicer nếu tìm được nguồn.
(2) Carbon — A2-03 = thư outputs/agent_mailbox/to_carbon/I006.md (phantom xoang + contract xfail strict). Sau đó Neon làm I006R (to_neon/I006R.md) kiểm chéo.
(3) Neon — A2-05: nghiên cứu phát hiện răng + đánh số FDI trên pano (model pretrained, license code/weights, đầu ra, chạy CPU được không). Ghi docs/research/A2-05_pano_fdi.md, mọi nhận định có URL.
```

**A3 — Registration CBCT–IOS–Bite**
```
(1) Neon — A3-01 = to_neon/I008.md (nghiên cứu AREG_IOSCBCT để port).
(2) Carbon — A3-02 = to_carbon/I004.md (phantom IOS + contract registration: TRE trên landmark giữ lại, gate phản chiếu/scale/sai đơn vị/ít răng; xfail strict). Đọc ghi chú I008 nếu đã có. Sau đó Neon làm I004R kiểm chéo.
KHÔNG implement registration (A3-03) cho tới khi Claude duyệt contract.
```

**A4 — Geometry, clearance, collision, đo xương (Carbon viết test trước, Neon implement)**
```
A4-01, nhánh wp/A4-01. Lỗi còn tồn tại: các hàm trong ivn/geom/geometry.py nhận mask là ndarray trần, chỉ kiểm shape → mask cùng shape nhưng khác affine (lưới khác) vẫn được đo.
Bước 1 (Carbon, commit riêng): tests/geom/test_grid.py — mask cùng shape khác affine phải bị GeometryError ở clearance_to_structure, width_profile, planned_augmentation; lệch nửa voxel cũng bị chặn; width_profile trả width_mm=None (không phải 0.0) khi trục ngoài xương.
Bước 2 (Neon): ivn/geom/grid.py (LabelMap(data: bool ndarray, affine 4x4) hoặc tham số mask_affine bắt buộc), sửa ivn/geom/geometry.py và ivn/geom/pipeline.py cho pass. Toàn bộ 85 test cũ phải vẫn pass; chỉ được sửa test cũ ở đúng chỗ kiểu trả về đổi từ 0.0 sang None, ghi rõ trong DONE. Không đổi ivn/frames.py.
Đây là code lõi: Claude sẽ review từng dòng.
```

**A5 — Phục hình, khớp cắn, implant planning**
```
(1) Carbon — A5-01 = to_carbon/I005.md (SPEC planner, đầu ra là ivn.decision.Candidate; planner không tự xếp hạng).
(2) Hydrogen — A5-02: ivn/catalog.py + config/catalogs/SYNTHETIC.json + tests/test_catalog.py. CatalogItem(manufacturer, model, ref, diameter_mm, length_mm, kind, platform). load_catalog(path) fail closed: trùng ref, thiếu trường, giá trị ≤0, đơn vị không phải mm → lỗi. Catalog mẫu ghi rõ SYNTHETIC, không phải sản phẩm thật.
```

**A7 — Decision Engine**
```
(1) Carbon — A7-01a = to_carbon/I014R.md. (2) Neon — A7-01b = to_neon/I014N.md. Hai người kiểm ĐỘC LẬP, không đọc thư của nhau trước khi viết xong. Không sửa code.
(3) Neon — A7-02 = to_neon/I016.md (khảo sát đối thủ, tính mới; mọi nhận định có nguồn).
```

**A9 — Slicer UI, báo cáo, chi phí**
```
(1) Carbon — A9-01 = to_carbon/I007.md (SPEC vỏ Slicer extension, chừa bước so sánh phương án).
(2) Neon — A9-02 = to_neon/I011.md (JSON schema case). Carbon kiểm sơ bộ I011C.
(3) Hydrogen — A9-03 = to_neon/I012.md (form chất lượng xương định tính). Carbon kiểm sơ bộ I012C.
```

**A10 — QA, tích hợp, Windows deployment (Hydrogen)**
```
A10-01 (nhánh wp/A10-01): scripts/setup_windows.ps1 (tạo venv bằng py -3, cài requirements, chạy pytest), scripts/run_tests_windows.bat, scripts/collect_logs.py (zip gồm commit, pip freeze, workstation_report.json nếu có, output pytest/traceback; TUYỆT ĐỐI không chép cases/, *.dcm, *.stl, *.ply, *.obj, *.nii*, *.nrrd; có --dry-run), scripts/make_snapshot.py (git archive HEAD → implantvn-<commit>.zip). Test tests/test_collect_logs.py: thư mục có .dcm giả không lọt vào zip. Thêm inbox/ và logs/ vào .gitignore.
A10-02 (nhánh wp/A10-02): scripts/check_portability.py quét ivn/ và scripts/: hardcode /Users, ~/, C:\, open() văn bản thiếu encoding, import chỉ-Mac, subprocess gọi lệnh chỉ-bash; exit≠0 khi vi phạm. tests/test_portability.py. Chạy trên main và dán kết quả vào DONE.
```

A6, A8 hôm nay chưa có việc ready (bị chặn, xem TASK_BOARD §3).

## 3. Khi Lead trả về CHANGES-REQUESTED
```
Đọc outputs/agent_mailbox/to_<agent>/<ID>_FIX.md trên main. Sửa trên đúng nhánh wp/<ID> (git merge main nếu cần), chạy lại pytest, cập nhật <ID>_DONE.md, báo Huy.
```
