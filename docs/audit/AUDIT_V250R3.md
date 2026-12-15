# V2-50 · Kiểm chéo độc lập vòng 3

VERDICT: PASS

Ngày 16/12/2026 · `team/AUDIT-V250R3` · `2c39769..2f305f4`. Đóng P1-A, P1-B và P2 `real_facts` của [vòng 2](AUDIT_V250R2.md) trong phạm vi đã thử. **P0** không phát hiện.

PythonSlicer trên macOS M1, phantom `r46` ở chế độ kiểm định. Dùng MRML, observer, presenter, đồ thị và KB tạm thật. Thay widget và lịch Qt bằng hàng đợi callback 0 ms. Dựng ống bán kính 1,2 mm như vòng 2, ba điểm cách nhau 4 mm ngang giữa thân implant, khe đầu +5,6 mm. Dời bằng `SetNthControlPointPositionWorld`, đo trực tiếp qua `read_points_ras → build_canal_draft → implant_gap_mm`. Chỉ mô phỏng duyệt trên phantom.

## P1-A · Đạt 2/2

Sau duyệt mô phỏng 1–7, chọn phương án gốc rồi gọi `approve()` ngay khi còn chờ. Dù `can_approve()` vẫn trả True trước khi gọi, `before_approve` chặn trước khi ghi. Tệp KB giữ nguyên từng byte, `_records()[rid]["review"]` vẫn là `None`. Lượt +0,8 mm mở bảng lần đầu sau khi dời điểm, không tạo presenter hay tệp KB. Cả hai không có chuyển trạng thái sang `approved`, kể cả sau callback trễ. Xem `decision_panel.py:1450–1456`, `shell_logic.py:525–591`, `real_plan.py:80–88`.

```text
A before SYNTH-3.0x10.0__p0000__gbr_0 live -0.30000000000100124 pending True S7 (4.17, False, 'PASS') enabled (True, [])
A reason Đầu vào ống thần kinh đã thay đổi: cần kiểm tra lại an toàn và nạp lại phương án Bước 8.
A DecisionPanelError gap -0.30000000000100124 editor True pending True -> False reviews 0 KB exists True plan draft_ai dv 1
A bind=False gap 0.7999999999989984 editor False pending True -> False reviews 0 KB exists False plan draft_ai dv 1
```

## P1-B · Đạt 10/10 và phục hồi

Mỗi lệnh dùng phiên mới đã duyệt mô phỏng 1–9, `real_decision_pose` trùng pose hiện tại. Dời đến −0,3 mm rồi cho đúng lần đọc kế tiếp ném `RuntimeError`. `_require_export`, `export_demo_report`, `export_xnav_research` đều ném `WorkflowGateError`. `switch_mode("patient_consultation")` ném `LayerError`, `prepare_patient_cost_options` ném `CostError`. Cả có và chưa có editor đều chỉ đọc một lần trước khi chặn, giữ `pending=True`, ẩn draft và giữ chế độ `clinician`.

Bốn bộ đếm lần đầu theo thứ tự `copy2`, bộ ghi XNav, `set_mode`, `present_options`. Đối chứng ống xa đi qua cả bốn. Đọc lần hai qua timer hoặc gọi lại trực tiếp đều xóa lỗi. Điểm đổi làm tăng một phiên bản `anatomy_canal` và khóa xuất. Trả về đúng tọa độ cũ trước lần đọc hai giữ nguyên phiên bản và log, cho phép kiểm xuất lại. Khi thử chuyển chế độ lần nữa sau đồng bộ với ống đã đổi, `set_mode` tự chặn trước khi đổi trạng thái. Xem `canal_panel.py:52–70,333–378`, `implant_edit.py:753–764`, `real_plan.py:92–102` và bốn lệnh shell. Trích log, True/False đầu dòng là có/chưa có editor.

```text
CONTROL True (4.17, False, 'PASS') (1, 1, 1, 1)
B True require WorkflowGateError pending=True UNKNOWN (0, 0, 0, 0) retry timer reads 2 dv 1 export False (-0.30000000000100124, True, 'FAIL')
B True require WorkflowGateError pending=True UNKNOWN (0, 0, 0, 0) retry timer reads 2 dv 0 export True (4.17, False, 'PASS')
CONTROL False (4.17, False, 'PASS') (1, 1, 1, 1)
B False switch LayerError pending=True None (0, 0, 0, 0) retry timer reads 2 dv 1 export False (-0.30000000000100124, True, 'FAIL')
B False cost CostError pending=True None (0, 0, 0, 0) retry timer reads 2 dv 1 export False (-0.30000000000100124, True, 'FAIL')
B False require WorkflowGateError pending=True None (0, 0, 0, 0) retry direct reads 2 dv 1 export False (-0.30000000000100124, True, 'FAIL')
B False require WorkflowGateError pending=True None (0, 0, 0, 0) retry direct reads 2 dv 0 export True (4.17, False, 'PASS')
R3 PASS A=2/2 B=10/10 same=2/2 direct=4/4 facts=2/2
```

## P2 · real_facts đạt 2/2

Dùng callback `canal_points` của `main_shell.py:642–656`. Từ đủ chín bước, lần đọc đầu sau dời điểm đã loại 7–9 và khớp trực tiếp đồ thị. `shell_logic.py:358–382` lấy các đầu vào trước khi chốt tập bước đã duyệt.

```text
FACTS True -0.30000000000100124 points 3 pending False approved [1, 2, 4, 6] graph [1, 2, 4, 6] export False
FACTS False -0.30000000000100124 points 3 pending False approved [1, 2, 4, 6] graph [1, 2, 4, 6] export False
```

## Ca mẫu, hồi quy và giới hạn

Mọi lượt pytest và PythonSlicer qua `resource_guard.py --kind python --wait`, `PYTHONPATH="$PWD"`, UTF-8, bảy giới hạn luồng đều bằng 1, bundle tại chỗ. `.venv` chung và PythonSlicer cùng trỏ đến đường dẫn dưới đây. Pytest `-q -n 1 -rs` chạy `tests/test_v2_50_opus_p1_clinical_gates.py` và ba tệp `test_decision_panel.py`, `test_slicer_shell.py`, `test_workflow_modes.py` trong `slicer/ImplantVN/tests/`. `scripts/slicer_v250_canal_consistency_check.py` so số đo và phần an toàn PDF trong bộ nhớ. Hàm trên vẫn là `UNKNOWN`.

```text
221 passed in 4.39s
[V2-50] ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V250R3/ivn/__init__.py
[V2-50] real_lower ai-mask S7 (2.065, False, 'PASS') evaluate_current (2.065, False, 'PASS') S8 (2.065, False) blocked7/8/9 [False, False, False]
[V2-50] real_lower gap+0.8 S7 (0.799999999998962, False, 'FAIL') evaluate_current (0.799999999998962, False, 'FAIL') S8 (0.799999999998962, False) blocked7/8/9 [True, True, True]
[V2-50] real_lower gap-0.3 S7 (-0.3000000000010352, True, 'FAIL') evaluate_current (-0.3000000000010352, True, 'FAIL') S8 (-0.3000000000010352, True) blocked7/8/9 [True, True, True]
[V2-50] real_lower invalid S7 (None, None, 'UNKNOWN') evaluate_current (None, None, 'UNKNOWN') S8 (None, None) blocked7/8/9 [True, True, True]
[V2-50] PythonSlicer real_lower Step7 == evaluate_current == Step8 == PDF PASS
[V2-50] real_upper no-canal S7 (34.833, False, 'UNKNOWN') evaluate_current (34.833, False, 'UNKNOWN') S8 (34.833, False) blocked7/8/9 [False, False, False]
[V2-50] PythonSlicer real_upper Step7 == evaluate_current == Step8 == PDF PASS
AST_39_OK 2c39769..2f305f4 6 files
AST_39_OK 112f7aa..HEAD 15 files
OK: 0 portability violations found.
Windows readiness: 256 files, 0 findings (advisory)
OK: WP V2-50 passed anti-shortcut & anti-overfit gate.
```

**Git trước commit báo cáo.** Diff hẹp 7 tệp (+493/−58), `112f7aa..HEAD` 19 tệp (+2840/−78), cả hai sạch `diff --check`. Không đổi G1–G3, `ivn/geom/`, `ivn/canal.py`, `ivn/safety_link.py`, `config/` hoặc `tests/contracts/`. Đã chạy `check_wp_gate.py --repo "$PWD" --wp V2-50 --base 112f7aa`.

**Tích hợp riêng.** `git merge-tree --write-tree main HEAD` tại main `689631e`, HEAD `2f305f4` trả 1, cây `5a22b4af56184027977b70632f0b8ff4e779febd`. Chỉ hai tệp chung với main. Git tự ghép `shell_logic.py` và báo xung đột `real_plan.py:538–589` trong `export_real_report` của cây thử. Đây là phần giao đã biết với V2-41, để Lead ghép ba chiều, không tính lỗi V2-50.

**Đối chiếu.** Ma trận B10, C01–C03. Trong `~/Desktop/blue` đã kiểm `x/kb/K2_canal_dossier.md`, `x/kb/findings/R_B_verification.md` mục 7–10, `x/tech/functions.sqlite` tại `0x140b2eb30`, `0x141a2b620`, `0x140e19010`, mục nerve trong `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{wizard,CNNRuntime_models_models}.xml` và `01_Original_Archive-004.7z` tại `BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml}`. Đối chiếu đoạn, dữ liệu thiếu và observer trong `~/Desktop/implant/opensource/` tại `Dental-CBCT-Viewer/src/core/safety.ts:32–86`, `dentistry-implant-planner/dentistry/plan_safety.py:262–298`, `Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py:192–218`.

**Giới hạn.** Khi khởi tạo MRML có dòng `No module named 'logic'`, probe hoàn tất mã 0. Không chạy GUI, toàn bộ pytest, bản ghép, Windows hay nghiệm thu lâm sàng. Không duyệt hay xuất tệp hai ca mẫu. P2 Undo/Redo Bước 5 của vòng 2 nằm ngoài đợt này.
