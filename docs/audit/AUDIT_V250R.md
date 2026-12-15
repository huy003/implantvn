# Kiểm chéo độc lập V2-50 sau bản vá

VERDICT: FAIL

**Đề nghị giữ ngoài main.** Đã chặn được lần duyệt lại 7–9 sau khi Bước 3 xử lý xong thay đổi. Vẫn còn một khoảng thời gian ngay sau khi điểm MRML đã di chuyển mà lệnh xuất đọc ống cũ và trả `PASS`. Ngoài ra, `SessionPanel` còn hai trường hợp gọi `before_action` khi không có lệnh để thực hiện.

Ngày 16/12/2026 · macOS M1 · `team/AUDIT-V250R` · mã kiểm `86feea33c98a6b223ad41f831df2f5c85addbc00`, trùng `team/V2-50` khi bắt đầu. Đối chiếu [AUDIT_V250.md](AUDIT_V250.md). Đường dẫn `logic/` và `ui/` dưới đây tính từ `slicer/ImplantVN/ImplantVNLib/`.

## P0

Không phát hiện P0 trong phạm vi đã chạy.

## P1-1b · Chặn được duyệt lại, còn đọc PASS cũ khi đang chờ cập nhật Bước 3

1. Trên phantom `r46` dựng ống bán kính 1,2 mm qua giữa thân implant, cách trục một khoảng bằng bán kính implant cộng 1,2 và 5,6 mm. Duyệt mô phỏng 1–9. Mask quyết định khe 4,17 mm. Gán `real_decision_pose` bằng pose hiện tại trên phantom để kiểm trực tiếp `real_plan._require_export` qua cả điều kiện Bước 8.
2. Về Bước 3. Dùng `SetNthControlPointPositionWorld` dời ba điểm tới khe −0,3 mm. Trước khi trả quyền điều khiển cho Qt, đọc trực tiếp `read_points_ras()`, dựng lại ống bằng `build_canal_draft` và đo với `implant_gap_mm`. Gọi `_require_export` và `export_demo_report` trong cùng lượt. Chặn tại `shutil.copy2` bằng bộ đếm để không ghi PDF.
3. Xử lý sự kiện ống, kiểm lại ngay, duyệt lại 3–6, gọi `ImplantVNShellView._on_approve_step` lần lượt 7, 8, 9 rồi gọi `_require_export`. Pose giữ nguyên. Từ khi xử lý sự kiện, `can_export_report()` giữ `False`. Bước 7 bị chặn bởi `FAIL`, Bước 8 và 9 bị khóa bởi bước trước. Cả ba đều có `approval_blocker` khi xét riêng.

PythonSlicer dùng node VTK/MRML và observer thật, thay widget và bộ lập lịch của `_CanalTimer` để tách hai thời điểm. Dưới đây là đầu ra trực tiếp.

```text
NATIVE MRML initial pending False live 5.599999999998996 editor (4.17, False, 'PASS') graph True require (4.17, False, 'PASS') copy_called True
NATIVE MRML pre-flush pending True live -0.30000000000100235 editor (4.17, False, 'PASS') graph True require (4.17, False, 'PASS') copy_called True
NATIVE MRML post-flush pending False live -0.30000000000100235 editor (-0.30000000000100235, True, 'FAIL') graph False require Chưa duyệt toàn chuỗi (Bước 9): không xuất PDF copy_called False
NATIVE MRML re-review pending False live -0.30000000000100235 editor (-0.30000000000100235, True, 'FAIL') graph False require Chưa duyệt toàn chuỗi (Bước 9): không xuất PDF copy_called False
```

**Xác nhận trên Slicer 5.8.1 với Qt và MRML thật.** Chọn chế độ Kiểm định chặt, nạp `r46`, dùng widget vẽ và node của panel. Gọi `_require_export` ngay sau lần di chuyển điểm cuối, rồi xử lý sự kiện Qt 0,2 giây. Lặp lại toàn bộ chuỗi duyệt nêu trên. Sau lần thử cuối, `approved_plan` ở `draft_ai`, `_require_export` báo chưa duyệt toàn chuỗi. Đổi bán kính 1,2 → 0,5 mm, Undo và Redo đều đồng bộ Bước 3 và 7. Trích các đoạn log giữ nguyên số đo, bỏ phần thông báo tiếng Việt bị Slicer ghép dòng.

```text
V250R Qt r46 5.8.1 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V250R/ivn/__init__.py
V250R Qt r46 1-9 5.599999999998996 PASS 4.17 export True
V250R Qt r46 immediate pending True export True require PASS
V250R Qt r46 settled -0.30000000000100124 export False
V250R Qt r46 3-6 re-approved -0.30000000000100124 FAIL collision True edited False current True
V250R Qt r46 attempt 7 approved False export False
V250R Qt r46 attempt 8 approved False export False
V250R Qt r46 attempt 9 approved False export False
V250R Qt r46 radius 0.39999999999899893 0.39999999999899893 FAIL current True
V250R Qt r46 undo -0.30000000000100124 -0.30000000000100124 FAIL current True
V250R Qt r46 redo 0.39999999999899893 0.39999999999899893 FAIL current True
```

`ui/canal_panel.py:288–290,315–343,385–393` đặt hẹn giờ 0 ms. Chỉ khi callback chạy mới cập nhật draft, version và editor. Trong lúc chờ, `clinician_canal()` trả đường cũ. `logic/workflow_gate.py:479–483` chỉ kiểm đồ thị. `logic/shell_logic.py:232–254,555–577` và `logic/real_plan.py:36–46,86–103` vẫn lấy được dữ liệu cũ. Việc tính lại với cùng draft cũ không phát hiện thay đổi trên node. Đây là khả năng gọi đồng bộ trước callback, chưa chứng minh người dùng bấm chuột kịp giữa hai sự kiện.

**Đề nghị sửa** Khi nhận thay đổi, đánh dấu nguồn ống đang chờ xử lý. Chặn phê duyệt và xuất trong thời gian này hoặc cập nhật đồng bộ trước khi kiểm lại cả đồ thị và báo cáo. Kiểm thêm trường hợp gọi xuất ngay sau khi di chuyển điểm, trước `processEvents()`. Giữ quy tắc đọc lại cùng điểm không tạo phiên bản mới.

**Đối chứng với đồ thị cũ.** Trong một phép thử riêng chỉ thay nguồn ống trên phantom, cố ý giữ nguyên đồ thị đã duyệt. Dù cờ xuất của đồ thị vẫn mở, `_require_export` đã từ chối cả −0,3 mm, +0,8 mm và lỗi FOV khi nguồn trả dữ liệu mới. Điều này phân biệt lỗi chờ cập nhật ở panel với kiểm tra bên trong hàm xuất.

## P1-1a · Đạt khi các bên đọc cùng nguồn đã cập nhật

`scripts/slicer_v250_canal_consistency_check.py` đạt trên cả hai ca. Script chỉ chạy `no-canal` ở hàm trên. Phép thử độc lập bổ sung chạy 5 nguồn × 2 ca × 2 trạng thái editor. Với mỗi ca, dùng một session, giữ pose, thay nguồn theo thứ tự trong bảng, trước khi tạo editor rồi lặp lại với editor đã tạo. So toàn bộ `asdict(SafetyReport)` của `evaluate_current` hai lần với Bước 7, toàn bộ metrics của ứng viên `build_real_decision_context` và từng dòng mục `safety` của `build_real_report_sections` với `lines_vi()`. Cả 20 tổ hợp khớp.

Phép thử dùng lại `_approved()` và cách chọn pose hàm dưới của script. Trên mask cục bộ, dùng implant D3,8 × 8 mm và ống thẳng bán kính 1,2 mm qua độ cao giữa thân. Đặt ba điểm dọc trục L, cách tâm đường vẽ −4, 0 và +4 mm. Dịch đường theo trục P một đoạn bằng 1,9 + 1,2 + khe đặt (mm). Hướng này khác hướng của script chính thức, nên chữ số cuối có thể khác. Sai số 0,35 mm và ngưỡng 1,5 mm chỉ dùng cho cấu hình thử trong bộ nhớ. Bảng giữ số đo đầu ra ở cả hai trạng thái.

| Ca | Nguồn / khe đặt (mm) | Khe đo (mm) | Hiệu dụng (mm) | Va chạm | Kết luận | `safety_report_blocker` chặn |
|---|---|---:|---:|---|---|---|
| real_lower | Mask | 2.065 | 1.715 | False | PASS | Không |
| real_lower | +5.6 | 2.065 | 1.715 | False | PASS | Không |
| real_lower | −0.3 | -0.30000000000105187 | -0.6500000000010518 | True | FAIL | Có |
| real_lower | +0.8 | 0.79999999999893 | 0.44999999999893003 | False | FAIL | Có |
| real_lower | Lỗi FOV | None | None | None | UNKNOWN | Có |
| real_upper | Không vẽ | 34.833 | 34.483 | False | UNKNOWN | Không |
| real_upper | +5.6 | 5.599999999998996 | 5.249999999998996 | False | UNKNOWN | Không |
| real_upper | −0.3 | -0.3000000000010019 | -0.6500000000010019 | True | UNKNOWN | Có |
| real_upper | +0.8 | 0.7999999999989966 | 0.44999999999899665 | False | UNKNOWN | Không |
| real_upper | Lỗi FOV | None | None | None | UNKNOWN | Không |

Hàm trên không có artifact `anatomy_canal`. Bốn đầu vào bổ sung đi qua provider trong bộ nhớ, ngoài đường vẽ của UI. `logic/real_unlock.py:360–377` chỉ áp ràng buộc thần kinh cho hàm dưới. `UNKNOWN` tổng ở hàm trên phù hợp cấu hình thử. Cột cuối chỉ xét bộ chặn an toàn, không kết luận ca được phép xuất. PDF được kiểm đến nội dung mục an toàn trong bộ nhớ.

## P1-1c · Đạt khi hủy kéo

Phantom lưới 0,5 mm, D3,8 × 8 mm, ống bán kính 1,2 mm, hai trục cách nhau 3,5 mm. Kỳ vọng 0,4 mm. Gọi trực tiếp `begin_drag()`, `set_clinician_canal()`, `_reject_drag()` với phần hiển thị giả. Trong khi kéo, cặp phiên bản báo cáo và nguồn thay đổi từ 0/0 sang 0/1. Sau khi từ chối, báo cáo cập nhật ngay 1/1 và trùng kết quả tính mới. Thử riêng cho phiên bản báo cáo lệch một đơn vị cũng làm `report_is_current=False` dù pose không đổi. Bộ pytest còn kiểm cả hai nhánh kết thúc tương tác.

```text
drag initial (2.8, False, 'PASS') current True version 0
drag pending True current False versions 0 1
drag rejected (0.39999999999899627, False, 'FAIL') current True versions 1 1 pending False resync False
```

## P1-2, P1-3 và P2

- **P1-2 và P2 ngoài FOV đạt.** Trên node MRML thật, FOV kết thúc tại x = 20 mm. Chuyển x từ trong ảnh đến 20.000001, đọc lại rồi chuyển tới 21.0. Phiên bản ống tăng đúng theo thay đổi, kế hoạch giữ `superseded`. Probe riêng từ chuỗi đã duyệt 1–9 xác nhận cờ xuất giữ `False`. Các test xóa 1/0 điểm và bán kính không hợp lệ cũng đạt.

```text
NATIVE MRML FOV 20.000001 v 3 plan superseded
NATIVE MRML FOV 20.000001 v 3 plan superseded
NATIVE MRML FOV 21.0 v 4 plan superseded
NATIVE MRML delete v 5
```

- **P1-3 đạt, P2 còn một phần.** Dùng tệp `.ivnsess.json` tạm của phantom `r16` để mở từ `r46` có cả Undo và Redo. Gây lỗi sau đổi gate, riêng ở `on_installed` và `apply_cad`. Cả hai lần đều bỏ liên kết, từ chối Undo, Redo và ghi lệnh. Thử `_record` không áp lại CAD. Đồ thị và log A/B không đổi. Riêng `save()` vẫn gọi `before_action` một lần trước khi phát hiện chưa gắn phiên. Khi đã gắn nhưng lịch sử rỗng và không có thay đổi chờ, `undo()` gọi callback một lần dù trả `None`.

```text
history install unbound True before_action 0 apply 0 graphs_equal True
history install after save before_action 1 saved False graphs_equal True
history apply_cad unbound True before_action 0 apply 0 graphs_equal True
history apply_cad after save before_action 1 saved False graphs_equal True
session unbound undo result SessionStateError before_action 0
session unbound redo result SessionStateError before_action 0
session unbound save result SessionStateError before_action 1
session empty bound undo result None before_action 1
session empty bound redo result None before_action 0
```

  `ui/session_panel.py:152–155,184–204` cần kiểm liên kết trước khi lưu. Với Undo, cần phân biệt không có việc chờ và có thay đổi đang đợi ghi vào lịch sử. Trường hợp thứ hai cần giữ hành vi gom thay đổi rồi hoàn tác như test hiện tại. Đây là kết quả gọi phương thức trực tiếp. Nút Undo bị vô hiệu hóa khi không có lịch sử.

- **P2-7 và test chặn merge đạt.** `tests/test_options.py` chạy trong nhóm 13 tệp và chạy riêng với `-q -n 1`, kết quả `19 passed in 0.96s`. Fixture nay kiểm `ReviewError` ngay tại transition rồi mô phỏng log cũ để kiểm lớp `ivn.options`. Tạo `ReviewGraph` mới cho từng mã trên dữ liệu tổng hợp. Từ chối AI giữ nguyên log và trạng thái. Kiểm tên không xác thực danh tính.

```text
actor AI+Reviewer under_review
actor AI—Reviewer under_review
actor claude under_review
actor AI Reviewer under_review
actor codex7 under_review
actor dr.claudette approved
actor dr_mai approved
actor dr_hai approved
```

- **P2-5, P2-6 đạt.** Môi trường launcher giả lập `win32` và `darwin` bỏ `PYTHONOPTIMIZE`, `PYTHONSTARTUP`, giữ PATH và dict đầu vào. `_Identity` so theo danh tính, giữ sống bundle đến khi bỏ khóa cuối cùng, kiểm bằng weakref và đối tượng có `__eq__` ném lỗi.

## Phạm vi git và phép kiểm

`git diff 112f7aa..HEAD` trước commit báo cáo có 3 commit, 15 tệp, +1741/−46 dòng, gồm báo cáo cũ. Riêng bản vá `51140aa..86feea3` có 10 tệp, +756/−76 dòng. `git diff --check 112f7aa..HEAD` sạch. Không có tệp chung với `112f7aa..74129d4`. `git merge-tree --write-tree main HEAD` tại `74129d47ceb3b11bd77d985e4eeda0695dc98d32` trả mã 0 và tree `f9ac9583253f358cd996d4a2378b7f9bb145baae`. So tree đó với main cũng chỉ có 15 tệp của nhánh. Không đụng `real_segmentation.py`, `multi_implant_step.py`, mã hình học G1–G3, `config/` hoặc `tests/contracts/`. Không merge, rebase hay push.

Chạy `.venv` chung với `PYTHONPATH="$PWD"`. Bộ `python -m pytest -q -n 1 -rs` gồm 12 tệp liệt kê trong [lượt trước](AUDIT_V250.md#pytest-và-cổng-tĩnh) và `tests/test_options.py`. Ba cổng chạy với `scripts/check_portability.py`, `scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"` và `scripts/check_wp_gate.py --repo "$PWD" --wp V2-50 --base 112f7aa`.

```text
/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V250R/ivn/__init__.py
SKIPPED [1] slicer/ImplantVN/tests/test_canal_step.py:76: could not import 'vtk': No module named 'vtk'
SKIPPED [1] slicer/ImplantVN/tests/test_canal_step.py:91: could not import 'vtk': No module named 'vtk'
268 passed, 2 skipped in 4.67s
OK: 0 portability violations found.
Windows readiness: 256 files, 0 findings (advisory)
OK: WP V2-50 passed anti-shortcut & anti-overfit gate.
```

PythonSlicer 3.9.10 có VTK/MRML, thiếu pytest. Kiểm thêm bằng probe riêng cho hình trụ bán kính 1,25 mm và thêm, dời, xóa điểm trên MRML. Giữ nguyên số lượt bỏ qua của pytest. Có dòng `No module named 'logic'` khi khởi tạo MRML, probe kết thúc mã 0 và đủ dấu kết thúc.

```text
NATIVE VTK bounds (-13.0, -3.0, -8.25, -5.75, 2.75, 5.25) open/nonmanifold edges 0
NATIVE COMPLETE
```

### REAL_CASES

Mọi lượt pytest và PythonSlicer qua `python3 /Users/dinhphuhuy/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py --kind python --wait -- env PYTHONPATH="$PWD"`. Qt qua cùng guard với `--kind slicer --wait -- env`. Dùng `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Script PythonSlicer chính thức trả mã 0.

```text
[V2-50] ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V250R/ivn/__init__.py
[V2-50] real_lower ai-mask S7 (2.065, False, 'PASS') evaluate_current (2.065, False, 'PASS') S8 (2.065, False) blocked7/8/9 [False, False, False]
[V2-50] real_lower gap+0.8 S7 (0.799999999998962, False, 'FAIL') evaluate_current (0.799999999998962, False, 'FAIL') S8 (0.799999999998962, False) blocked7/8/9 [True, True, True]
[V2-50] real_lower gap-0.3 S7 (-0.3000000000010352, True, 'FAIL') evaluate_current (-0.3000000000010352, True, 'FAIL') S8 (-0.3000000000010352, True) blocked7/8/9 [True, True, True]
[V2-50] real_lower invalid S7 (None, None, 'UNKNOWN') evaluate_current (None, None, 'UNKNOWN') S8 (None, None) blocked7/8/9 [True, True, True]
[V2-50] PythonSlicer real_lower Step7 == evaluate_current == Step8 == PDF PASS
[V2-50] real_upper no-canal S7 (34.833, False, 'UNKNOWN') evaluate_current (34.833, False, 'UNKNOWN') S8 (34.833, False) blocked7/8/9 [False, False, False]
[V2-50] PythonSlicer real_upper Step7 == evaluate_current == Step8 == PDF PASS
```

### Nguồn đối chiếu và giới hạn

- **BSR** tại `/Users/dinhphuhuy/Desktop/blue`. Đối chiếu B10 trong `ALGORITHM_TRANSFER_MATRIX.csv`, `x/kb/K2_canal_dossier.md`, `x/kb/findings/R_B_verification.md` mục 7–10, `x/tech/functions.sqlite` tại BlueSkyPlan.exe `0x140b2eb30`, `0x141a2b620`, `0x140e19010`, `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_CNNRuntime_models_models.xml` và `01_Original_Archive-004.7z` gồm `BlueSkyPlan/BlueSkyPlan4/wizard.xml` và `CNNRuntime/models/models.xml`.
- **OSS** tại `/Users/dinhphuhuy/Desktop/implant/opensource`. Đọc `Dental-CBCT-Viewer/src/core/safety.ts:32–86`, `dentistry-implant-planner/dentistry/plan_safety.py:262–298` và `DentCraft/crates/dentcraft/src/history.rs:93–119`. Đối chiếu khoảng cách theo đoạn, xử lý số đo thiếu và lịch sử chỉnh sửa. Phát hiện còn lại liên quan thời điểm đọc dữ liệu và gọi callback.
- **Giới hạn** Chỉ mô phỏng duyệt trên phantom. Không duyệt hai ca mẫu, không xuất PDF ca mẫu. Chưa chạy toàn bộ pytest, máy Windows, đối chiếu bằng chuột trên máy trạm hoặc nghiệm thu lâm sàng.
