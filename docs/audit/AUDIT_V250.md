# Kiểm chéo độc lập V2-50

VERDICT: FAIL

**Đề nghị giữ bản vá ngoài main.** Bước 7 đo đúng khi chỉnh ống trong luồng thông thường, nhưng có thể duyệt lại kế hoạch đang báo va chạm. Đường tính lại cho Bước 8 và PDF còn bỏ qua ống tay. Một test ngoài bộ chỉ định cũng đang đỏ. Không phát hiện P0 trong phạm vi kiểm tra.

Ngày 15/12/2026 · Codex 7, OpenAI · macOS · `team/AUDIT-V250` · mã kiểm tra `dcfc7a885109cb960108cb9725b0ee044baf7cb0` (trùng `team/V2-50`). Đây là kiểm chứng phần mềm trên phantom và hai ca mẫu BlueSky cục bộ. Chỉ mô phỏng duyệt trên đồ thị thử nghiệm tổng hợp. Không duyệt ca mẫu, không xuất báo cáo ca thật, chưa chạy trên Windows hay nghiệm thu lâm sàng.

## Phát hiện P1

### P1-1a · Bước 8 và PDF tính lại theo mask AI dù Bước 7 thấy va chạm

`logic/implant_edit.py:1505–1507` gắn ống và lỗi vào editor. `logic/real_plan.py:30–33` tạo lại `EditContext.from_bundle(...)` và gọi `evaluate_pose` ngay. Cả hai trường `clinician_canal` và `clinician_canal_error` đều trở về `None`. Hàm này cấp số cho `build_real_decision_context` (dòng 48) và `export_real_report` (dòng 125). Tệp `real_plan.py` nằm ngoài diff, được đọc để xác minh nơi sử dụng kết quả.

Giữ cùng session, pose, mask, cấu hình và nguồn ống. Gọi `build_editor_for_session`, thay nguồn, `sync_clinician_canal`, so `editor.last_report` với `real_plan.evaluate_current(session)[2]`. PythonSlicer dùng mask thật của `real_lower` cho kết quả dưới đây. Mỗi bộ ba là khe mm, cờ va chạm, kết luận.

```text
AUDIT downstream real_lower S7 0.7999999999989558 False FAIL evaluate_current 2.801 False PASS
AUDIT downstream real_lower S7 -0.3000000000011087 True FAIL evaluate_current 2.801 False PASS
AUDIT downstream real_lower S7 None None UNKNOWN evaluate_current 2.801 False PASS
```

Đây là kết quả hàm đo với cấu hình thử riêng cho ống. Các cổng khác vẫn áp dụng khi xuất PDF thật. Đề nghị dùng chung hàm dựng ngữ cảnh theo session cho Bước 7, Bước 8 và báo cáo. Kiểm tra cả đường ống lỗi và trường hợp editor chưa được tạo.

### P1-1b · Bước 7 báo FAIL, vẫn duyệt lại tới Bước 9

1. Dùng phantom `r46` có sẵn, pose gốc, ống thẳng bán kính 1,2 mm đi ngang giữa thân implant. Đặt tâm ống cách trục bằng bán kính implant cộng 1,2 mm cộng 5,6 mm. Duyệt 1–9 trên đồ thị thử. Khe nhỏ hơn đến từ mask, 4,17 mm.
2. Quay về Bước 3, giữ nguyên implant và dịch ống đến khe −0,3 mm. Xuất bị khóa ngay. Duyệt lại 3–6. Bước 7 thấy va chạm và báo `FAIL`, nhưng `is_edited=False` vì pose chưa đổi.
3. Gọi đúng handler `ImplantVNShellView._on_approve_step` lần lượt cho 7, 8, 9. `approved_plan` trở về `approved`, `can_export_report()` thành `True`. Tái hiện trên phantom độc lập, sau đó bằng nút Qt thật ở chế độ Kiểm định chặt với `r46` trong Slicer 5.8.1. Không xuất tệp PDF. Cùng lần chạy Qt, đổi bán kính sang 0,5 mm, Undo, Redo và mở lại `.ivnsess.json` đều cập nhật đúng Bước 7 ngay, kể cả trước khi xử lý tiếp hàng đợi Qt.

```text
AUDIT QT R46 initial PASS 4.17 export True
AUDIT QT R46 after edit export False s3 gap -0.30000000000100235
AUDIT QT R46 recheck FAIL True edited False current True blocker None
AUDIT QT R46 after review plan approved export True
AUDIT QT R46 r=.5 s3 0.3999999999989976 s7 0.3999999999989976 FAIL current True
AUDIT QT R46 undo s3 -0.30000000000100235 s7 -0.30000000000100235 FAIL current True
AUDIT QT R46 redo s3 0.3999999999989976 s7 0.3999999999989976 FAIL current True
AUDIT QT R46 open s3 -0.30000000000100235 s7 -0.30000000000100235 FAIL current True
AUDIT QT R46 settled s3 -0.30000000000100235 s7 -0.30000000000100235 FAIL current True
AUDIT QT R46 points 1 version 3 -> 4 plan superseded export False
AUDIT QT R46 points 0 version 4 -> 5 plan superseded export False
AUDIT QT R46 done
```

`logic/implant_edit.py:990–998` chỉ chặn `FAIL` khi `self.is_edited`. Điều kiện đã có tại dòng 891 của bản `112f7aa`, nay bỏ lọt lỗi phát sinh chỉ từ việc đổi ống. `logic/shell_logic.py:223–230` và `ui/main_shell.py:1022–1039` chuyển tiếp kết quả này. Đề nghị chặn lỗi an toàn hiện tại kể cả khi pose gốc hoặc vừa khôi phục. Thêm kiểm thử duyệt lại toàn chuỗi sau khi chỉ sửa ống.

### P1-1c · Có thể giữ PASS cũ khi hủy kéo implant

Phantom, gọi callback thật của `SlicerImplantScene`, giả lập phần hiển thị và ma trận. Bắt đầu kéo khi mask đo 2,8 mm. Trong lúc `pending`, đồng bộ ống có khe 0,4 mm, rồi kết thúc kéo bằng transform có scale nên bị từ chối. `set_clinician_canal` cập nhật context nhưng hoãn đo (dòng 943–953). `_reject_drag` chỉ so pose (1071–1079). Pose khôi phục trùng pose cũ, lần đồng bộ tiếp theo thấy cùng đối tượng ống và bỏ qua. Chưa tái hiện thứ tự sự kiện này bằng chuột trên máy trạm.

```text
AUDIT rejected drag cached 2.8 PASS current True fresh 0.39999999999899183 FAIL resync False pending False
```

Đề nghị vô hiệu hóa báo cáo ngay khi đổi nguồn ống và đo lại sau cả hai nhánh chấp nhận hoặc từ chối kéo. So sánh cả phiên bản ống khi xác định `report_is_current`.

## P1-1 · Đối chiếu giải tích và ca mẫu

Dùng grid 0,5 mm cho phantom riêng, implant D3,8 × 8 mm, ống thẳng ba điểm, bán kính 1,2 mm. Lấy khoảng cách từ trục tới tâm ống trừ 1,9 và 1,2 mm. Trên `real_lower` dùng mask phân đoạn gốc, đặt pose thử cạnh voxel biên của mask, ống tay dựng theo cùng công thức. Cấu hình riêng trong bộ nhớ, sai số 0,35 mm, ngưỡng hiệu dụng 1,5 mm, chỉ để kiểm tra phần mềm. Khe hiệu dụng lấy min của hai nguồn sau trừ sai số, va chạm lấy OR.

| Đầu vào | Kỳ vọng Bước 3 (mm) | Đo Bước 3 (mm) | Bước 7 phantom (mm) | Bước 7 real_lower (mm) | Kết quả cả hai |
|---|---:|---:|---:|---:|---|
| Chỉ mask AI | — | — | 2,800 | 2,801 | PASS |
| Ống gần | 0,400 | 0,400 | 0,400 | 0,400 | FAIL, hiệu dụng 0,050 |
| Ống gần | 0,800 | 0,800 | 0,800 | 0,800 | FAIL, hiệu dụng 0,450 |
| Giao nhau | −0,300 | −0,300 | −0,300 | −0,300 | FAIL, va chạm |
| Ống xa | 5,600 | 5,600 | 2,800 | 2,801 | PASS, lấy mask |
| Một điểm, r = 0, r < 0 hoặc ngoài FOV 10⁻⁶ voxel | Không đo | — | None | None | UNKNOWN, cả ba chỉ số đều None |

So toàn bộ `asdict(SafetyReport)` với mã `git show 112f7aa:.../logic/implant_edit.py` nạp riêng trong bộ nhớ. Kết quả trùng trên ba pose không vẽ tay đã thử, gồm `real_upper` không có artifact `anatomy_canal`. Với cấu hình phantom chỉ ràng buộc tỷ lệ chứa trong xương, hàng ống lỗi là `UNKNOWN` nhưng tổng vẫn `PASS` vì hàng này không tham gia quyết định (`logic/implant_edit.py:808–820`). Cổng nghiêm ngặt hàm dưới yêu cầu ngưỡng thần kinh ở `logic/real_unlock.py` (`_MANDIBLE_ONLY`).

## P1-2 · Hủy duyệt khi chỉnh ống

Mỗi nhánh bắt đầu từ chuỗi 1–9 đã duyệt giả lập, xuất mở, quay lại Bước 3. Mỗi lần đổi sang 1, 0 điểm, r ≤ 0 hay ngoài FOV đầu tiên đều tăng đúng một phiên bản và khóa xuất. Sau chỉnh hợp lệ rồi xóa còn một điểm, log duyệt cũ vẫn có tác dụng. Ở 0 điểm, Bước 7 quay về mask AI theo quy ước không có ống, Bước 3 vẫn chặn duyệt và báo cáo vẫn khóa.

```text
AUDIT draft 1->0 no graph delta draft_ai 1
AUDIT 1->0 version 2 -> 3 plan superseded export False s7 UNKNOWN
AUDIT then 0 version 3 -> 4 plan superseded export False s7 PASS
AUDIT 0 version 2 -> 3 plan superseded export False s7 PASS
AUDIT r=0 version 2 -> 3 plan superseded export False s7 UNKNOWN
AUDIT r=-0.1 version 2 -> 3 plan superseded export False s7 UNKNOWN
AUDIT FOV version 2 -> 3 plan superseded export False s7 UNKNOWN
AUDIT repeat FOV same point version 3 -> 3 plan superseded export False s7 UNKNOWN
AUDIT edited->1 version 3 -> 4 plan superseded export False s7 UNKNOWN
```

**P2 còn lại.** Kéo cùng điểm từ x = 20,000001 tới 21 mm khi FOV kết thúc ở 20 mm. Lần kéo thứ hai không tăng version. `logic/canal_step.py:261–268` dùng chuỗi lỗi, bán kính và số điểm làm khóa khi đọc thất bại. `ui/canal_panel.py:324–330` nhận `changed=False`. Cần phân biệt tọa độ đã đổi và lần đọc lại không đổi. Không thấy phê duyệt cũ được giữ hay xuất được mở trong nhánh này.

## P1-3 · Lỗi mở phiên

Dùng hai bundle tổng hợp `r46` và `r16`, lưu/nạp tệp `.ivnsess.json` thật trong thư mục tạm. Lịch sử ca A có cả Undo và Redo. Chèn lỗi sau đổi gate B tại callback cài đặt và riêng tại `apply_cad`. Cả hai lần `_stack is None`, `_bound is None`, cả ba lệnh ném `SessionStateError`. Gọi thêm `_record` không vẽ lại snapshot. Đồ thị và log A/B giữ nguyên.

```text
AUDIT install unbound=True blocked ['undo', 'redo', 'record'] applied 0 graphs_identical True before_action calls 2
AUDIT apply_cad unbound=True blocked ['undo', 'redo', 'record'] applied 0 graphs_identical True before_action calls 2
```

Đạt yêu cầu cách ly A/B đã thử. `ui/session_panel.py:132–135,185–204` vẫn cho Undo/Redo gọi `before_action` trước khi từ chối nếu stack rỗng. Hai lần gọi này không làm đổi hai đồ thị trong probe.

## P2 và hồi quy

- **P2-7.** Mỗi phép thử tạo một `ReviewGraph` riêng. `transition(..., "approved")` từ chối và giữ `under_review` cho cả 13 giá trị `codex`, `codex7`, `openai`, `gpt-5`, `claude`, `gemini`, `agent_1`, `bot`, `assistant`, `llm`, `""`, `system`, `AI Reviewer`. Cả 5 mã `bs_nguyen_van_bai`, `dr_hoang_hai`, `dr_dai`, `BS-01`, `dr.linh` đều được chấp nhận.
- **P2-7 còn hở ở ranh giới từ.** `ivn/review.py:29–51` tách theo danh sách ký tự và kiểm tiền tố. Dấu cộng và gạch ngang dài chưa được tách, tiền tố `claude` chặn cả `claudette`. Đề nghị kiểm từ với dấu phân cách Unicode và hậu tố model có chủ đích. Bộ lọc tên không xác thực người duyệt.
- **P2-5 đạt.** `launcher.build_environment` bỏ `PYTHONOPTIMIZE` và `PYTHONSTARTUP` trên cả `win32` và `darwin` mô phỏng, giữ nguyên PATH và dict đầu vào.
- **P2-6 đạt.** `ui/prosthetic_panel.py:43–54,435–438` giữ tham chiếu qua `_Identity`. Probe dùng hai bundle có `__eq__` ném lỗi, so khóa theo danh tính và kiểm bằng weakref. Giải phóng khóa cuối cùng cũng giải phóng được bundle cũ. Ba tệp hồi quy phục hình đều nằm trong lượt pytest dưới đây.

```text
AUDIT transition rejected 13 accepted 5
AUDIT token 'AI+Reviewer' accepted True
AUDIT token 'AI—Reviewer' accepted True
AUDIT token 'AI Reviewer' accepted False
AUDIT token 'AI_Reviewer' accepted False
AUDIT token 'dr.claude' accepted False
AUDIT token 'dr.claudette' accepted False
AUDIT token 'dr_mai' accepted True
AUDIT token 'dr_hai' accepted True
AUDIT win32 clean
AUDIT darwin clean
AUDIT identity + lifetime PASS
```

**Test chặn merge.** Tái hiện riêng lỗi nêu trong thư DONE. `tests/test_options.py:305` dùng `claude` để dựng trạng thái cho lớp kiểm tra thứ hai, nay bị từ chối ngay bởi `ivn/review.py:86`. Cần cập nhật fixture để mô phỏng dữ liệu cũ và vẫn kiểm tra lớp `ivn.options`. Giữ chặn AI tại `ReviewGraph`.

```text
>       g_sneak.transition("anatomy_canal", "approved", by="claude")
E               ivn.review.ReviewError: AI/agent không được duyệt
FAILED tests/test_options.py::test_patient_mode_blocks_ai_approval_attempts
1 failed in 0.74s
```

## Phạm vi và kiểm chứng độc lập

`git diff 112f7aa..HEAD` trước commit audit có 1 commit, 9 tệp, +794/−8 dòng. Đã đọc hết diff và thư DONE. Danh sách khớp tuyệt đối. Không đổi `real_segmentation.py`, `multi_implant_step.py` hay tệp ngoài phạm vi V2-50. Giao giữa danh sách dưới đây và diff `112f7aa..main` tại `74129d4` rỗng. `git diff --check 112f7aa..HEAD` sạch.

```text
M	ivn/review.py
A	outputs/agent_mailbox/to_claude/V2-50_DONE.md
M	slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py
M	slicer/ImplantVN/ImplantVNLib/logic/launcher.py
M	slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py
M	slicer/ImplantVN/ImplantVNLib/ui/prosthetic_panel.py
M	slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py
M	slicer/ImplantVN/ImplantVNLib/ui/session_panel.py
A	tests/test_v2_50_opus_p1_clinical_gates.py
```

`git merge-tree --write-tree main HEAD` trả mã 0, không xung đột tại cả hai mốc. `main` đã tiến trong lúc kiểm. Không merge, rebase hay push.

| main | HEAD kiểm | Tree |
|---|---|---|
| `e9bd628` | `dcfc7a8` | `4cfe7dc3e854dc7f19009f1fc6a33a7449d9f850` |
| `74129d4` | `dcfc7a8` | `cffd801253c6d68b1132f436f9980005081d868c` |

### Pytest và cổng tĩnh

Chạy trong `AUDIT-V250` bằng `.venv` chung. Chạy đúng 12 tệp được giao và test lỗi riêng ở trên. Chưa chạy toàn bộ repo. Trích nguyên văn các dòng kết quả.

```sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -c 'import ivn; print(ivn.__file__)'
pytest -q -n 1 tests/test_v2_50_opus_p1_clinical_gates.py \
  tests/test_v2_39_release_gate_and_canal_p2.py \
  tests/test_v2_26_launcher.py \
  tests/test_v2_40_panel_regressions.py \
  tests/test_a1132_canal_prosthetic.py \
  tests/test_audit_a1127_28.py \
  tests/test_core.py \
  slicer/ImplantVN/tests/test_v2_35_canal_edit_ui.py \
  slicer/ImplantVN/tests/test_canal_step.py \
  slicer/ImplantVN/tests/test_v2_31_session_roundtrip.py \
  slicer/ImplantVN/tests/test_session_adapter.py \
  slicer/ImplantVN/tests/test_implant_edit.py
python scripts/check_portability.py
python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"
python scripts/check_wp_gate.py --repo "$PWD" --wp V2-50 --base 112f7aa
```

```text
/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V250/ivn/__init__.py
193 passed, 2 skipped in 8.38s
OK: 0 portability violations found.
Windows readiness: 255 files, 0 findings (advisory)
OK: WP V2-50 passed anti-shortcut & anti-overfit gate.
```

Kiểm lại riêng `pytest -q -rs slicer/ImplantVN/tests/test_canal_step.py` xác định hai lượt bỏ qua.

```text
SKIPPED [1] slicer/ImplantVN/tests/test_canal_step.py:76: could not import 'vtk': No module named 'vtk'
SKIPPED [1] slicer/ImplantVN/tests/test_canal_step.py:91: could not import 'vtk': No module named 'vtk'
13 passed, 2 skipped in 1.35s
```

### REAL_CASES

`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Dùng `~/Applications/Slicer.app/Contents/bin/PythonSlicer` và `Contents/MacOS/Slicer --no-splash --no-main-window --additional-module-paths "$PWD/slicer/ImplantVN" --python-script ... --exit-after-startup`.

PythonSlicer chạy `scripts/slicer_canal_edit_check.py` và `scripts/slicer_session_roundtrip_check.py` sau khi chạy ngoài sandbox để khởi động được `python-real`. Cả hai trả mã 0. Có thông báo `No module named 'logic'` lúc khởi động, sau đó từng script xác nhận đúng worktree và in đầy đủ kết quả.

```text
[V2-35] ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V250/ivn/__init__.py
[V2-35] PythonSlicer real_lower geometry/pathway PASS
[V2-35] PythonSlicer real_upper geometry/pathway PASS
[V2-31] ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V250/ivn/__init__.py
[V2-31] PythonSlicer real_lower bundle + segmentation PASS
[V2-31] PythonSlicer real_upper bundle + segmentation PASS
[V2-31] clinic synthetic PASS opaque reference, relocated store, no source paths
```

**Slicer Qt/MRML.** Lần đầu script chỉnh ống dừng tại dòng 118, `assert sp.current_cad.canal_radius_mm == 1.5` sau `_pump(0.1)`, dù tiến trình trả 0. Đầu ra không có dấu PASS. Lần chạy riêng với môi trường theo launcher, bỏ `PYTHONPATH` và không sửa script, đủ dấu PASS. Chưa phân lập nguyên nhân khác biệt. Cần kiểm cả log khi nghiệm thu. Script phiên trả 0, đủ các dấu PASS. Trích log của hai lần thành công.

```text
[V2-35] real_lower K10 mm 2.5000000 -> 1.4921875 -> 0.7921875
[V2-35] real_lower PASS drag/edit/insert/delete, FOV, Undo/Open, graph
[V2-35] real_upper PASS hidden/refused, scene closed
[V2-31] Slicer 5.8.1
[V2-31] real_lower PASS undo/redo x6, apex=0.000 mm, canal=3, landmarks=4 groups, window=1, graph+log exact
[V2-31] real_upper PASS undo/redo x5, apex=0.000 mm, canal=0, landmarks=4 groups, window=1, graph+log exact
[V2-31] clinic synthetic PASS opaque reference, relocated store, no source paths
```

Một probe Qt bổ sung trên `real_lower` dừng với mã 143 trước khi có số đo. Theo yêu cầu giới hạn RAM của điều phối, không chạy thêm Slicer. Đối chiếu trực tiếp Bước 7 ngay sau Undo/Redo/Open ở trên dùng Qt với `r46`. Hai script chính thức trên ca mẫu và probe PythonSlicer là các lượt độc lập đã hoàn tất.

### Đối chiếu nguồn

- **BSR.** Trong `/Users/dinhphuhuy/Desktop/blue`, đối chiếu `x/kb/findings/R_B_registration_safety_L3.md` §2.5 và mục B10 của ma trận chuyển giao, tra `x/tech/functions.sqlite` cho BlueSkyPlan.exe tại `0x140b2eb30`, `0x140e19010`, `0x140730e80`, đọc thao tác vẽ tay trong `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml` và kiểm kê `01_Original_Archive-004.7z` có `BlueSkyPlan/BlueSkyPlan4/wizard.xml`, `CNNRuntime/models/models.xml` và executable.
- **OSS.** Trong `/Users/dinhphuhuy/Desktop/implant/opensource`, đối chiếu `Dental-CBCT-Viewer/src/core/safety.ts:32–86`, `dentistry-implant-planner/dentistry/plan_safety.py:130–170,262–295` và `DentCraft/crates/dentcraft/src/history.rs:93–119`. Kiểm min theo đoạn, xử lý thiếu số đo, tính lại khi sửa tay và ràng buộc lịch sử với đúng ca. Diff không sửa công thức hình học K7/K10 hay các điều kiện biên G1–G3. Phát hiện tập trung vào nơi lấy dữ liệu và sử dụng kết quả.
