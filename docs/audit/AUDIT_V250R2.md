# V2-50 · Kiểm chéo độc lập vòng 2

VERDICT: FAIL

**Đề nghị giữ ngoài main.** Hai P1 còn mở. Nút duyệt riêng của Bước 8 có thể ghi nhận phương án cũ trong khi điểm MRML đã đổi. Nếu lần đọc điểm đầu tiên ném ngoại lệ, cổng xuất còn có thể dùng lại `PASS` cũ sau khi timer hết chờ. Khi đọc thành công, cả 64 phép thử ở các đường được vá đều đạt. Hai lỗi `before_action` của [vòng trước](AUDIT_V250R.md) đã được sửa. Ngoài ra, phép ghép thử sạch tại `3e55b01` nhưng xung đột sau khi main nhận V2-41.

Ngày 16/12/2026 · macOS M1 · `team/AUDIT-V250R2` tại `124de219d3f65e471c600722fd7e3ca40c7fe5e5`, trùng `team/V2-50` lúc bắt đầu. Đường dẫn `ui/`, `logic/` và `decision_panel.py` tính từ `slicer/ImplantVN/ImplantVNLib/`. Chỉ mô phỏng duyệt trên phantom, dùng kho tri thức tạm.

## P0

Không phát hiện P0 trong phạm vi đã kiểm.

## P1 · Duyệt trực tiếp trong bảng quyết định Bước 8 bỏ qua đồng bộ ống

1. Nạp phantom `r46` ở chế độ kiểm định. Dựng ống bán kính 1,2 mm bằng ba điểm cách nhau 4 mm, vuông góc với trục implant tại giữa thân. Đặt tâm đường cách trục bằng bán kính implant cộng 1,2 và 5,6 mm. Duyệt mô phỏng 1–7. Mở bảng quyết định, chọn chính `bundle.selected_option_id` là `SYNTH-3.0x10.0__p0000__gbr_0`.
2. Dùng `SetNthControlPointPositionWorld` dời cả ba điểm tới khe −0,3 mm. Kiểm trực tiếp từ `read_points_ras()` qua `build_canal_draft` và `implant_gap_mm`. Trong cùng lượt, khi `pending=True`, gọi `DecisionPanelPresenter.approve()`. PythonSlicer dùng presenter thật qua `bind_demo_decision_panel`, thay phần chứa widget và lịch gọi Qt.
3. Gọi `switch_mode("patient_consultation")`. Lệnh này đồng bộ, từ chối chuyển chế độ và hạ `approved_plan` về nháp. Presenter vẫn ghi nhận `accepted`. Trích log theo thứ tự khe trực tiếp, cờ chờ, báo cáo editor, trạng thái kế hoạch và kết quả `can_approve()`.

```text
before presenter -0.30000000000100124 True (4.17, False, 'PASS') draft_ai (True, [])
after presenter accepted True approved patient True review accepted
patient blocked
after sync False (-0.30000000000100124, True, 'FAIL') draft_ai False accepted
```

Thử lại với +0,8 mm khi chưa tạo editor, **chỉ mở bảng lần đầu sau khi dời điểm**. Đọc lại bản ghi bằng `knowledge_base._records()[proposal_record_id]["review"]` trước và sau `flush_pending()`. Trước khi gọi duyệt chưa có review. Sau flush, bản ghi vẫn chứa `accepted` dù kế hoạch đã về nháp. Bước 9 chưa duyệt nên cờ xuất đóng cả hai lần.

```text
first_bind 0.7999999999989984 editor None pending True enabled (True, [])
before_flush pending True plan approved KB accepted export False
after_flush pending False plan draft_ai KB accepted export False
```

`decision_panel.py:1867–1873` gọi presenter riêng. Tại dòng 1392–1421 và 1442–1499, presenter kiểm người duyệt và đồ thị, ghi `KnowledgeBase.record_review` rồi chuyển `approved_plan`. Đường này không đi qua `ui/main_shell.py:1024–1049`. `logic/shell_logic.py:502–529` cũng có thể dùng lại bảng cũ. Cờ `patient True` là kết quả hỏi đồ thị trực tiếp, chưa có chuyển chế độ thành công ở phép thử này.

**Ranh giới chứng cứ** Hai phản ví dụ trên thực thi presenter và MRML thật bằng PythonSlicer. Liên kết từ nút Qt tới presenter được kiểm trong mã. Probe Qt bổ sung có Undo/Redo dừng ở Bước 5 như mô tả bên dưới. Lượt Qt tách riêng không lấy được khóa `/tmp/ivn_slicer.lock` trong 1.800 giây. Chưa xác nhận bằng bấm nút Qt riêng của Bước 8.

**Cách kiểm bản sửa** Gọi hàm kiểm của phiên ngay trước khi ghi review, đồng bộ ống rồi kiểm lại phiên bản đầu vào, phụ thuộc Bước 8 và báo cáo hiện hành. Nếu đã đổi, yêu cầu nạp lại phương án. Cần chứng minh cả log KB và đồ thị đều không có lần duyệt mới khi kích hoạt nút riêng trong lúc timer còn chờ.

## P1 · Một lần đọc MRML lỗi làm mất thay đổi đang chờ

Từ chuỗi 1–9 đã duyệt mô phỏng trên `r46`, giữ pose và gán `real_decision_pose` trùng pose đó để đi qua kiểm tra Bước 8 của `_require_export`. Dời điểm tới −0,3 mm như trên. Sau khi đo trực tiếp, cho **duy nhất lần gọi kế tiếp** tới `scene.read_points_ras()` ném `RuntimeError`. Các lần sau gọi hàm gốc. Lặp trên phiên mới cho từng lệnh, chặn ghi tại `shutil.copy2` và `ivn.xnav_case_export.export_xnav_research`. Đây là phép tiêm lỗi có chủ đích, chưa quan sát thấy ngoại lệ này tự phát trong hai ca mẫu.

```text
FAULT require live -0.30000000000100124 reads 1 pending False graph True editor (4.17, False, 'PASS') result (4.17, False, 'PASS') copy False xnav False
FAULT delivered reads 1 live -0.30000000000100124 graph True editor (4.17, False, 'PASS')
FAULT retried reads 2 graph False (-0.30000000000100124, True, 'FAIL')
FAULT pdf live -0.30000000000100124 reads 1 pending False graph True editor (4.17, False, 'PASS') result copied copy True xnav False
FAULT xnav live -0.30000000000100124 reads 1 pending False graph True editor (4.17, False, 'PASS') result written copy False xnav True
FAULT cost live -0.30000000000100124 reads 1 pending False graph True editor (None, None, 'UNKNOWN') result X copy False xnav False
FAULT switch live -0.30000000000100124 reads 1 pending False graph True editor (None, None, 'UNKNOWN') result patient_consultation copy False xnav False
FAULT COMPLETE
```

`ui/canal_panel.py:51–58,315–343,385–402` xóa `pending` trước callback. Nếu đọc lỗi trước khi đổi draft và version, `logic/implant_edit.py:717–747` chuyển ngoại lệ thành lỗi nguồn nhưng không giữ cờ cần đọc lại. Lần đồng bộ sau trả draft cũ. `logic/real_plan.py:86–104` và `logic/shell_logic.py:559–584,626–650` vì vậy có thể dùng lại báo cáo cũ. Chạy hết callback đã xếp hàng vẫn chỉ có một lần đọc. Chủ động gọi lại `_queue_update()` rồi kiểm xuất mới đọc lần hai và chặn. Với chế độ bệnh nhân và chi phí, dòng 666–672 và 708–725 chỉ hỏi đồ thị sau đồng bộ, dù editor vừa chuyển sang `UNKNOWN`. Các từ `copied` và `written` trong log đánh dấu hàm trả về sau khi gọi bộ đếm. Không ghi PDF hay XNav.

**Cách kiểm bản sửa** Giữ lỗi hoặc trạng thái chưa đồng bộ đến khi đọc thành công và cập nhật phiên bản. Từ chối duyệt, xuất, tư vấn và trình bày chi phí trong thời gian đó, cả khi chưa có editor. Lặp lại ngoại lệ một lần rồi giao callback trễ và thử lại với cùng tọa độ để kiểm hồi phục.

## P2 · Trạng thái các bước và số điểm lấy ở hai thời điểm

`logic/shell_logic.py:344–359` tính `done` trước `num("canal_points")`. Từ bản vá này, callback ở `ui/main_shell.py:642–656` có thể flush và hủy kết quả duyệt ngay giữa hai phép đọc. Gọi trực tiếp `real_facts()` trên phantom đã duyệt mô phỏng 1–9, dùng đúng callback của shell và chuyển tới −0,3 mm khi đang chờ. So với trạng thái từng bước ngay lúc trả về.

```text
FACTS 3 pending False approved [1, 2, 3, 4, 5, 6, 7, 8, 9] graph [1, 2, 4, 6] export False
facts 0 [1, 2, 3, 4, 5, 6, 7, 8, 9] False missing8 False
facts 1 [1, 2, 4, 6] False missing8 True
```

Hai dòng cuối đối chiếu `gate.can_open_step(8)` và `bool(missing_for_step(8, ...))` với bộ khóa cấu hình thử đủ trường cho Bước 8. Chỉ lần đọc thứ hai mới báo thiếu duyệt Bước 7. Nên lấy các đầu vào có thể phát sinh cập nhật trước khi đọc `approved_steps`. Chưa thấy xuất thành công do riêng lỗi này.

## P2 · Sau Undo/Redo ống, Bước 5 mở nhưng không thể duyệt lại

Trên Slicer 5.8.1, nạp `r46`, duyệt mô phỏng 1–2, đặt ba điểm ở Bước 3. Lịch sử còn rỗng và timer đang chờ. Gọi `session_panel.undo()` trong cùng lượt Qt. Nút Undo đang tắt, nên probe gọi trực tiếp phương thức. Callback chạy một lần, Undo trả về 0 điểm và Redo phục hồi đủ 3 điểm cùng draft. Sau khi xử lý sự kiện và duyệt 3–4, `_on_approve_step(5)` vẫn để trạng thái `superseded`. Probe Qt dừng tại assertion Bước 5 dù launcher trả mã 0. Các đoạn log đầu tiên cho biết `can_undo` và `has_pending_edits()`.

```text
R2QT initial False False
R2QT empty history, pending False True button False
R2QT undo before 1 points 0 redo True
```

Đối chứng độc lập với `CADCommandStack` và `WorkflowGate` thật. Dùng `record_placement_edit`, ghi lệnh với `applied=True`, rồi so ba nhánh trước khi duyệt 3–5. Một lần sửa ống thật tiếp theo đưa Bước 5 về nháp được.

```text
stack current points 3 open5 True bone draft_ai
step5 approved
stack redo points 3 open5 True bone superseded
ReviewError bone_measurements: superseded -> approved không hợp lệ
stack re_edit points 3 open5 True bone draft_ai
step5 approved
```

`logic/session_state.py:552–570,604–621` gọi `graph.new_version` khi phát lại, thiếu bước tạo bản nháp mới cho các phụ thuộc như `logic/workflow_gate.py:402–437`. `ivn/review.py` không cho chuyển trực tiếp từ `superseded`. Đây là lỗi cản trở quy trình, không mở cổng sai. Hai tệp logic này không đổi từ `112f7aa`, chưa có bằng chứng bản vá mới gây ra. Nên kiểm thêm luồng tái tạo và duyệt lại Bước 5 sau phục hồi, giữ yêu cầu duyệt thủ công.

## Các đường đã sửa và hồi quy

### P1-1b · Khi đọc thành công

PythonSlicer, MRML và observer thật. Thay bộ hẹn giờ bằng hàng đợi giữ nguyên các callback 0 ms của `_CanalTimer`, thay widget hiển thị. Mỗi lệnh bắt đầu từ chuỗi 1–9 đã duyệt mô phỏng, timer mới chờ sau ba lần dời cả đường. Gọi lệnh ngay, không xử lý sự kiện giữa chừng. Sau lệnh, giao lại toàn bộ callback cũ và kiểm version, log và báo cáo. Trước mỗi nhóm, đường xuất đối chứng với ống xa trả `PASS`, hai bộ đếm xuất đều nhận một lần gọi, chuyển chế độ và trình bày giá đều thành công. Đặt lại bộ đếm trước khi thử trường hợp nguy hiểm.

| Đường thử | Kết quả cho cả −0,3 và +0,8 mm, có và chưa có editor |
|---|---|
| `clinician_canal()`, `flush_pending()` | Đọc đường mới, cờ chờ tắt, khóa xuất |
| `_require_export`, `export_demo_report`, `export_xnav_research` | `WorkflowGateError`, không gọi bộ ghi |
| `approval_blocker(7/8/9)`, `plan_safety_blocker`, `evaluate_current` | Có lý do chặn, báo cáo tính mới `FAIL` |
| `_on_approve_step(7/8/9)` | Không duyệt được, kể cả khi duyệt lại 3–6 sau flush |
| `switch_mode`, `prepare_patient_cost_options` | `LayerError`, `CostError` |
| Dời đi rồi trả về đúng ba tọa độ cũ trước khi gọi `_require_export` | Version, log duyệt và cờ xuất giữ nguyên |

15 lệnh × 2 khe × 2 trạng thái editor, thêm 4 lần trả về tọa độ cũ. Mỗi thay đổi thực tăng đúng một version. `True/False` đầu dòng là có/chưa có editor. `graph` là `can_export_report()`. Cổng thuần đồ thị trong `logic/workflow_gate.py:347–372,460–483` không đọc MRML, vẫn có thể trả trạng thái cũ trước khi phiên đồng bộ. Đường PDF và XNav ca thật cùng đi qua `_require_export`. Gói nghiên cứu ở chế độ kiểm định cũng dùng cổng đó. PDF nháp chế độ Trải nghiệm ghi `ESTIMATED/UNKNOWN` riêng.

```text
CONTROL True (4.17, False, 'PASS') True True
MRML True require -0.30000000000100124 WorkflowGateError pending False graph False dv 1 S7 (-0.30000000000100124, True, 'FAIL')
MRML True xnav 0.7999999999989984 WorkflowGateError pending False graph False dv 1 S7 (0.7999999999989984, False, 'FAIL')
MRML True return 5.599999999998996 ok pending False graph True dv 0 S7 (4.17, False, 'PASS')
TOTAL True -0.3 16 pdf 0 xnav 0
TOTAL True 0.8 16 pdf 0 xnav 0
TOTAL False -0.3 16 pdf 0 xnav 0
TOTAL False 0.8 16 pdf 0 xnav 0
settled False [False, False, False] False
NATIVE COMPLETE
```

**Đối chứng ở lớp đồ thị.** Mỗi lượt dùng một phantom mới đã duyệt mô phỏng đến bước liền trước. Gọi trực tiếp `WorkflowGate.approve_step` trong khi chờ, sau đó flush. Cả ba bước đều có cửa sổ đọc cũ ở lớp này. `export True` là cờ đồ thị, chưa gọi hàm xuất. Các đường shell đã đồng bộ ở bảng trên chặn được cùng thao tác khi đọc MRML thành công.

```text
raw 7 0.7999999999989984 pending True approved True export False
sync 7 approved False export False
raw 8 0.7999999999989984 pending True approved True export False
sync 8 approved False export False
raw 9 0.7999999999989984 pending True approved True export True
sync 9 approved False export False
```

### P1-1c, P1-2 · Hủy kéo, ra ngoài FOV và xóa điểm

Trong khi kéo, thay ống rồi gọi `_reject_drag` với phần vẽ implant giả. Phiên bản báo cáo bắt kịp phiên bản ống và toàn bộ báo cáo trùng phép tính mới. FOV của phantom này kết thúc tại x = 19,9 mm. Di chuyển ra ngoài thêm 0,000001 mm, đọc lại, rồi ra ngoài 1 mm. Chỉ hai thay đổi thật tăng phiên bản. Xóa từng điểm tiếp tục khóa xuất.

```text
rejected (61, 62) (62, 62) (0.7999999999989984, False, 'FAIL')
FOV 19.900001 dv 1 plan superseded export False
FOV 19.900001 dv 1 plan superseded export False
FOV 20.9 dv 2 plan superseded export False
deleted 3/3 dv 5
```

### P1-3 và hai P2 của SessionPanel · Đạt

Đếm lời gọi thật của `_before_action` quanh `ShellSessionAdapter._flush_editor`. Kiểm `ui/session_panel.py:154–214` và `ui/session_adapter.py:276–307`. Save sau khi đổi gate hoặc unbind bị từ chối trước callback. Undo/Redo rỗng không có việc chờ trả `None`. Với pose implant thay 0,35 mm đang chờ debounce và lịch sử rỗng, Undo chốt một lần, phục hồi pose cũ, Redo phục hồi pose mới. Mở tệp phiên tạm `r16` từ `r46` có cả Undo và Redo, gây lỗi lần lượt tại hai điểm sau đổi gate. Undo, Redo, Save, ghi lệnh và `_record` không làm thay đổi đồ thị hay log của cả hai ca.

```text
empty 0
swapped+unbound before 0
pending implant on_installed before 1 restored True redo True
failure on_installed unbound True before 0 apply 0 graphs_equal True
pending implant apply_cad before 1 restored True redo True
failure apply_cad unbound True before 0 apply 0 graphs_equal True
SESSION COMPLETE
```

## REAL_CASES · P1-1a đạt trên hai ca mẫu tại chỗ

`scripts/slicer_v250_canal_consistency_check.py` chạy bằng PythonSlicer, mã thoát 0. Trích log nguyên văn.

```text
[V2-50] ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V250R2/ivn/__init__.py
[V2-50] real_lower ai-mask S7 (2.065, False, 'PASS') evaluate_current (2.065, False, 'PASS') S8 (2.065, False) blocked7/8/9 [False, False, False]
[V2-50] real_lower gap+0.8 S7 (0.799999999998962, False, 'FAIL') evaluate_current (0.799999999998962, False, 'FAIL') S8 (0.799999999998962, False) blocked7/8/9 [True, True, True]
[V2-50] real_lower gap-0.3 S7 (-0.3000000000010352, True, 'FAIL') evaluate_current (-0.3000000000010352, True, 'FAIL') S8 (-0.3000000000010352, True) blocked7/8/9 [True, True, True]
[V2-50] real_lower invalid S7 (None, None, 'UNKNOWN') evaluate_current (None, None, 'UNKNOWN') S8 (None, None) blocked7/8/9 [True, True, True]
[V2-50] PythonSlicer real_lower Step7 == evaluate_current == Step8 == PDF PASS
[V2-50] real_upper no-canal S7 (34.833, False, 'UNKNOWN') evaluate_current (34.833, False, 'UNKNOWN') S8 (34.833, False) blocked7/8/9 [False, False, False]
[V2-50] PythonSlicer real_upper Step7 == evaluate_current == Step8 == PDF PASS
```

**Đối chiếu bổ sung 20/20.** Giữ một phiên cho mỗi ca. Thay nguồn lần lượt khi chưa có editor rồi lặp lại với editor. So `asdict(SafetyReport)`, toàn bộ metrics của ứng viên Bước 8 và từng dòng `safety` của PDF trong bộ nhớ. Dùng lại cách chọn pose và giá trị thử của script (sai số 0,35 mm, ngưỡng 1,5 mm). Dựng độc lập ống bán kính 1,2 mm dọc trục L tại giữa implant D3,8 × 8 mm, lệch theo P. Cả hai trạng thái cho cùng kết quả bên dưới. Hàm trên không có `anatomy_canal`, các đường vẽ bổ sung chỉ được đưa qua provider thử. `UNKNOWN` vẫn là kết luận tổng ở hàm trên.

| Nguồn hoặc khe đặt (mm) | real_lower · khe, va chạm, kết luận | real_upper · khe, va chạm, kết luận |
|---|---|---|
| Không vẽ | `(2.065, False, 'PASS')` | `(34.833, False, 'UNKNOWN')` |
| +5,6 | `(2.065, False, 'PASS')` | `(5.599999999998996, False, 'UNKNOWN')` |
| −0,3 | `(-0.30000000000105187, True, 'FAIL')` | `(-0.3000000000010019, True, 'UNKNOWN')` |
| +0,8 | `(0.79999999999893, False, 'FAIL')` | `(0.7999999999989966, False, 'UNKNOWN')` |
| Lỗi FOV | `(None, None, 'UNKNOWN')` | `(None, None, 'UNKNOWN')` |

### Slicer 5.8.1 với Qt và MRML

`scripts/slicer_canal_edit_check.py` trả mã 0. Slicer cảnh báo thiếu thanh công cụ vì không mở cửa sổ chính và API `SetNthControlPointPositionFromArray` đã cũ. Trích log.

```text
[V2-35] ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V250R2/ivn/__init__.py
[V2-35] real_lower K10 mm 2.5000000 -> 1.4921875 -> 0.7921875
[V2-35] real_lower PASS drag/edit/insert/delete, FOV, Undo/Open, graph
[V2-35] real_upper PASS hidden/refused, scene closed
```

`scripts/slicer_session_roundtrip_check.py` trả mã 0. Hai ca mẫu dùng bản sao tạm. Lượt clinic dùng dữ liệu tổng hợp.

```text
[V2-31] ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V250R2/ivn/__init__.py
[V2-31] Slicer 5.8.1
[V2-31] real_lower PASS undo/redo x6, apex=0.000 mm, canal=3, landmarks=4 groups, window=1, graph+log exact
[V2-31] real_upper PASS undo/redo x5, apex=0.000 mm, canal=0, landmarks=4 groups, window=1, graph+log exact
[V2-31] clinic synthetic PASS opaque reference, relocated store, no source paths
```

## Phạm vi Git và bộ kiểm

`git diff 3d3990e..124de21` có 9 tệp, +221/−11 dòng. `git diff 112f7aa..HEAD` trước commit báo cáo có 5 commit, 17 tệp, +2117/−47 dòng, gồm hai báo cáo trước và thư V2-50. `git diff --check` sạch ở cả hai khoảng. Không chạm G1–G3, `ivn/geom/`, `config/` hay `tests/contracts/`. `ivn/review.py` có thay đổi từ đợt trước. Hai mốc đầu của `git merge-tree --write-tree main HEAD` trả mã 0, không có tệp chung từ mốc `112f7aa`. So cây kết quả với từng main ở hai mốc đó đều chỉ có 17 tệp của nhánh.

| main khi kiểm | Cây kết quả |
|---|---|
| `3e55b013bddc012351fad64e36a8315336a381ba` | `48059d4e0eb398304ab2cc69c6f030b69513212b` |
| `1b2c33a9f3a3bf192788ef840adbf760912178da` | `89b52beffaeb28c7a7fa0328362bac2f6457a6ac` |
| `9b9f44b1f193759ca1767f13736435e57590b41e` | Mã 1, cây có xung đột `8bf60f44a62174269aec83ba7f4ff18daaacdc50` |
| `689631e91a8dcf232310d9085dc46948ed6f01b7` | Mã 1, cùng xung đột `bb9838b6b7aa0f9995aeef904f4b1a33439a6198` |

**Trở ngại tích hợp riêng.** Khi main nhận V2-41 trong lúc kiểm, hai nhánh cùng sửa `logic/shell_logic.py` (Git ghép tự động) và `logic/real_plan.py` (xung đột tại `export_real_report`, dòng 530–581 của cây thử). Cần giữ cả kiểm chứng trình tự khoan của V2-41 và báo cáo đã kiểm lại từ `_require_export` của V2-50 khi tích hợp. Các phép chạy bên dưới đều trên `124de21`, chưa kiểm bản tích hợp.

```text
CONFLICT (content): Merge conflict in slicer/ImplantVN/ImplantVNLib/logic/real_plan.py
```

Mọi lượt pytest và PythonSlicer dùng `resource_guard.py --kind python --wait -- env PYTHONPATH="$PWD"`, giới hạn OpenBLAS, OMP, MKL, vecLib, NumExpr, VTK SMP và ITK ở 1 luồng. Qt dùng `--kind slicer --wait -- env` và `--no-splash --no-main-window`. Dùng `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` và `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Python của `.venv` chung trỏ đúng worktree.

`python -m pytest -q -n 1 -rs` chạy 12 tệp [liệt kê ở vòng đầu](AUDIT_V250.md#pytest-và-cổng-tĩnh) cộng `tests/test_options.py`. Lượt 3 tệp chạy riêng `test_session_state.py`, `test_session_adapter.py` và `test_slicer_shell.py` dưới `slicer/ImplantVN/tests/`. Lượt gộp bỏ trùng `test_session_adapter.py` và thêm `tests/test_canal.py`, `tests/test_canal_bsr.py`, tổng 17 tệp. Hai dòng cuối pytest lần lượt cho `test_options.py` riêng và nhóm bổ sung `test_decision_panel.py`, `test_workflow_modes.py`, `test_decision_hardening.py`. Không cộng các lượt trùng.

```text
/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V250R2/ivn/__init__.py
271 passed, 2 skipped in 6.02s
59 passed in 1.56s
SKIPPED [1] slicer/ImplantVN/tests/test_canal_step.py:76: could not import 'vtk': No module named 'vtk'
SKIPPED [1] slicer/ImplantVN/tests/test_canal_step.py:91: could not import 'vtk': No module named 'vtk'
384 passed, 2 skipped in 6.03s
19 passed in 0.97s
64 passed in 1.30s
```

PythonSlicer kiểm riêng hình trụ bán kính 1,25 mm, bán kính từng đỉnh, biên hở và cạnh không đa tạp. Probe MRML kiểm thêm, dời, xóa điểm trên node thật. Khi khởi tạo MRML có dòng `No module named 'logic'`, các probe hoàn tất mã 0. Giữ nguyên hai lượt bỏ qua của pytest.

```text
native VTK (-13.0, -3.0, -8.25, -5.75, 2.75, 5.25) 0
```

Ba cổng chạy bằng `scripts/check_portability.py`, `scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"` và `scripts/check_wp_gate.py --repo "$PWD" --wp V2-50 --base 112f7aa`.

```text
OK: 0 portability violations found.
Windows readiness: 256 files, 0 findings (advisory)
OK: WP V2-50 passed anti-shortcut & anti-overfit gate.
```

## Đối chiếu và giới hạn

- BSR tại `/Users/dinhphuhuy/Desktop/blue`. Đối chiếu B10, C01–C03 trong ma trận chuyển giao, `x/kb/K2_canal_dossier.md`, `x/kb/findings/R_B_verification.md` mục 7–10, `x/tech/functions.sqlite` BlueSkyPlan.exe `0x140b2eb30`, `0x141a2b620`, `0x140e19010`. Kiểm các mục nerve trong `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{wizard,CNNRuntime_models_models}.xml` và `01_Original_Archive-004.7z` tại `BlueSkyPlan/BlueSkyPlan4/wizard.xml`, `CNNRuntime/models/models.xml`.
- OSS tại `/Users/dinhphuhuy/Desktop/implant/opensource`. Đối chiếu khoảng cách đoạn và dữ liệu thiếu trong `Dental-CBCT-Viewer/src/core/safety.ts:32–86`, `dentistry-implant-planner/dentistry/plan_safety.py:262–298`, lịch sử trong `DentCraft/crates/dentcraft/src/history.rs:78–119`, observer và nút báo cáo trong `Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py:192–218`. Các nguồn này giúp lập phép thử. Kết luận về thứ tự callback dựa trên thực thi trực tiếp mã ImplantVN.
- Chưa chạy toàn bộ pytest, máy trạm Windows hay nghiệm thu lâm sàng. Không duyệt hai ca mẫu, không xuất PDF/XNav ca mẫu. Không thử thao tác chuột thủ công trong khoảng 0 ms. Chỉ thay đổi báo cáo này, không merge, rebase hoặc push.
