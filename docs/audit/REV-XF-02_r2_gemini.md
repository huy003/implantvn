### Báo cáo kiểm độc lập `REV-XF-02`

**Tóm tắt đối chiếu 6 hạng mục:**
1. **Căn cứ BlueSky L3 (`verified_L3.json`, `DEEP-B12A_dossier.md`):** Khớp đầy đủ địa chỉ hàm & hằng số: 19 ô `0x709..0x71b` (`BP!140a8dda0`/`140a8e000`/`140a8ec20`, nâng cấp hợp lý từ sentinel `-1` sang fail-closed `SessionStateError`); `R = 1,25 mm`, nhập đường kính `D = 2R ∈ [0,1; 50,0] mm` bước `0,1 mm`, trần `min(2,5; R)` **chỉ** áp cho nháp AI (`BP!140a921a0`/`140338590`/`140a906f0`); rút gọn RDP ưu tiên cắt vượt `> 10,0 mm` trước độ lệch tích có hướng `> 1,0 mm` (`BP!140dcceb0`/`140dcd930`), có lý do kỹ thuật xác đáng khi bổ sung chia `hi - 1` để bảo đảm mọi dây cung đầu ra `≤ 10,0 mm` và từ chối đường khép kín; đối chiếu spline đóng `R31-01` (`BP!140730e80`/`1401f57a0`/`140a97ae0`/`140aa4300`/`140aa2fc0`/`14071c5c0`/`140aa34c0`/`140a913b0`/`140a93020`/`140a951b0`) chỉ thay thế đầu mút `t ≤ 0 → 0,0001`, `t ≥ 1 → 0,9999` ở `bsr_sample("validator")`, đồng thời giữ centripetal `α = 0,5` + `bounded_polyline ≤ 0,01 mm` cho đường đo an toàn chính.
2. **Logic / đơn vị / fail-closed:** Đổi `RAS↔LPS` qua `ivn.frames`, đơn vị `mm`, bảo toàn cổng fail-closed (`None`/`UNKNOWN`/`canal_unknown`) ở cả đơn trụ và đa trụ, giữ nguyên vi phạm va chạm từ mask AI (`OR`) ngay cả khi ống bác sĩ lỗi.
3. **Ngưỡng lâm sàng:** `config/presets/canal_bsr_observed.json` gắn `preset_source="bsr_observed"`, `requires_doctor_confirmation=true`, trích đúng `BP!*` và DOI `10.1902/jop.2006.060197`, `10.1111/j.1600-0501.2011.02261.x` từ `LIT_THRESHOLDS.md` (#1b, #6); ngưỡng dò quai mặc định trong `extract_ian_canals_from_mask` đã bỏ mốc cứng `1,0 mm` để dùng độ phân giải voxel `spacing_xyz.max()`.
4. **Test:** [test_xf02_canal_multi_rdp.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/tests/test_xf02_canal_multi_rdp.py#L1-L376) kiểm hành vi thật với đáp án giải tích (cung tròn `R=20` ở 2 vị trí `SE(3)`, `nextafter`, đạo hàm giải tích `n=2/3/4`, `x(u)=2u²-u³` trên đường `157×64`, khoảng cách đa ống/đa trụ, trạm cuối `6,01 mm`); không xóa hay nới contract test cũ.
5. **Phạm vi & quy tắc:** Các file ngoài bảng `XFER_PLAN.md` (`implant_edit.py`, `multi_implant_step.py`, `session_adapter.py`, `session_autosave.py`, `case_qc_dashboard.py`, `main_shell.py`) đều cần thiết để nối đa ống xuyên suốt và không đụng WP song song; không có PHI/đường dẫn ca thật trong mã/test; không thêm nhãn `"RESEARCH ONLY"` hay cổng chữ ký bác sĩ mới.
6. **Tích hợp pipeline + Slicer UI:** Đã nối thật từ Step 3 (`CanalPanel`/`SlicerCanalScene`) qua `CADState.canals`/undo-redo/autosave, `RealFacts`, `case_qc_dashboard` tới Step 7 (`implant_edit`, `multi_implant_step`), gỡ nhánh trùng trong [ai_anatomy_extractors.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/ivn/ai_anatomy_extractors.py#L1-L65) (giữ `evaluate_anterior_loop_safety_zone` tại [canal.py:2292-2430](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/ivn/canal.py#L2292-L2430)) và có báo cáo chạy Slicer 5.8 trên `real_lower`/`real_upper`. *(Lưu ý môi trường: pre-tool hook từ chối đọc `MEMORY.md` ngoài worktree và `docs/CURRENT_STATE.md` do phiên đăng nhập reviewer phụ hết hạn; toàn bộ file kế hoạch, căn cứ L3, diff và mã nguồn liên quan trong worktree đã đọc đầy đủ.)*

---

### Phát hiện theo mức độ

#### P0
- Không có.

#### P1
- Không có.

#### P2
1. **[canal_panel.py:563-571](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L563-L571), [canal_panel.py:714-715](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L714-L715), [canal_panel.py:950-951](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L950-L951), [canal_panel.py:1016-1018](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L1016-L1018) (kèm [canal_panel.py:366-371](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L366-L371), [canal_panel.py:615-616](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L615-L616), [canal_panel.py:974-976](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L974-L976))**
   - **Lý do:** Bấm `"Đặt điểm trên lát cắt"` khi chưa có ống tạo ô `0x709` (`side="unknown"`, 0 điểm). Nếu chưa đặt điểm mà bấm `"Thêm ống trái/phải"` (`add_canal`), panel cấp thêm ô `0x70a` thay vì tái sử dụng ô `0x709` rỗng. Khi `0x70a` đã đủ `≥ 2` điểm, `clinician_canal()` và `cad_inputs()` bỏ qua `0x709` (Step 7 nhận đường ống hợp lệ), nhưng `minimum_draft_points`, `_update_status()` và `approval_blocker()` vẫn tính `0x709` là ống chưa hoàn tất nên khóa duyệt CS-2 và báo `canal_points = 0` cho đến khi xóa tay `0x709`.
   - **Đề xuất sửa:** Trong `add_canal(side)`, nếu đang có ô `side == "unknown"` mở khóa, hiển thị và `not scene.point_indices()`, gán lại `scene.side = side` và kích hoạt ô đó thay vì cấp ô mới.

2. **[canal_panel.py:772-780](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L772-L780)**
   - **Lý do:** `_diameter_changed` / `_radius_changed` gọi thẳng `radius_from_diameter_mm()` mà không bắt `CanalStepError`. Nếu đầu vào lập trình/mock truyền giá trị ngoài `[0,1; 50,0]` hoặc `NaN`/`Inf`, ngoại lệ ném ra trước `_set_radius` và `_queue_update()`, làm `_diameter` lệch `_radius`, không đặt `_sync_error` và để `clinician_canal()` giữ nguyên `draft` cũ cho tới lần `refresh()`/`approval_blocker()` tiếp theo.
   - **Đề xuất sửa:** Bắt `CanalStepError` trong `_diameter_changed`, gán `self._sync_error`, gọi `self._invalidate_step7_on_fault(self._sync_error)` và cập nhật `self._status` để fail-closed tức thì.

3. **[canal_panel.py:1447](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L1447), [canal_panel.py:1518](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L1518) (kèm [session_adapter.py:248-250](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py#L248-L250))**
   - **Lý do:** `apply_ai_canal_draft()` đã dựng nháp và ghi `ReviewGraph` đồng bộ ở dòng 1447 nhưng dòng 1518 chỉ gọi `self._queue_update()` (qua 2 nhịp timer `0 ms`: `_CanalTimer` → `adapter._sync_timer`). Nếu gọi nối tiếp `set_locked(True)`, `add_canal()` hoặc áp nhánh AI thứ hai trước khi `_sync_timer` nổ, `flush_pending()` chỉ khởi động `_sync_timer` chứ chưa chạy `_sync_inputs()`, làm hai thao tác bị gộp chung vào một bước lịch sử `CADCommandStack`.
   - **Đề xuất sửa:** Ghi đồng bộ `adapter._live_edit(ARTIFACT_ID, self.cad_inputs())` ngay cuối `apply_ai_canal_draft()` tương tự `_record_slots()` (`canal_panel.py:555-558`).

#### P3
1. **[canal.py:271-273](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/ivn/canal.py#L271-L273)**
   - **Lý do:** Nếu caller truyền trực tiếp chuỗi điểm vào `simplify_control_points_bsr` có điểm trùng liên tiếp ở vị trí bị cắt (ví dụ `[(0,0,0), (6,0,0), (10.5,0,0), (10.5,0,0)]`), đoạn con `(2, 3)` có `length == 0 <= _MIN_SEGMENT_MM` nên ném `CanalError` thay vì bỏ điểm trùng.
   - **Đề xuất sửa:** Khử các điểm liên tiếp cách nhau `<= _MIN_SEGMENT_MM` (ánh xạ lại `preserve_indices`) ở đầu `simplify_control_points_bsr`.

2. **[canal_panel.py:259](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L259), [canal_panel.py:973-976](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L973-L976)**
   - **Lý do:** Dòng 259 tính `len(reduced) < len(pts)` sau khi `np.insert` đã chèn thêm `apex`, nên khi RDP bớt đúng 1 điểm sẽ hiện `"đã lấy mẫu còn N/N điểm"`. Dòng 973 chỉ lấy `self._scene.error` nên ẩn lý do lỗi cụ thể của ống không đang chọn khi có nhiều ống.
   - **Đề xuất sửa:** Đổi cờ ở dòng 259 thành `len(reduced) < len(canal.centerline_lps)` và lấy lỗi đầu tiên khác `None` trên `self._scenes.values()` trong `_update_status()`.

3. **[session_autosave.py:157-159](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/ivn/session_autosave.py#L157-L159), [session_state.py:1023](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/slicer/ImplantVN/ImplantVNLib/logic/session_state.py#L1023)**
   - **Lý do:** `_encode_cad` lược bỏ `"canals"` khi rỗng nhưng `_EMPTY_OMITTED_LIST_KEYS` chưa có `"canals"`, gây báo `canal_changed=True` giả nếu đối chiếu với payload có `"canals": []`.
   - **Đề xuất sửa:** Thêm `"canals"` vào `_EMPTY_OMITTED_LIST_KEYS`.

4. **[canal.py:2435-2436](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/ivn/canal.py#L2435-L2436), [canal.py:3663](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-02/ivn/canal.py#L3663)**
   - **Lý do:** `BSR_OBSERVED_CANAL_RADIUS_MM = 1.25` và `BSR_SAFETY_MARGIN_MM = 2.0` vẫn đặt cứng cấp module thay vì đọc từ `config/presets/canal_bsr_observed.json`.
   - **Đề xuất sửa:** Đọc mặc định từ `canal_bsr_observed.json` (hoặc nhận qua tham số từ caller) để tránh lệch nguồn khi chỉnh preset.

VERDICT: PASS_WITH_NOTES