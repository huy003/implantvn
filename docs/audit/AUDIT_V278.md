# AUDIT-V278 — Kiểm toán độc lập `V2-78` (`77dffd1`) · Claude Sonnet 5.5 High

**VERDICT: PASS** — 0 P0 · 0 P1 · 1 P2 · 2 P3. Không sửa code production/test; không mở Slicer GUI.

## 1. Phạm vi & tích hợp
- `git diff eeaa3ba..HEAD --stat`: đúng 4 tệp (`ivn/report_pdf.py`, `session_state.py`, `tests/test_v2_78_*.py`, `V2-78_DONE.md`). `tests/contracts/` 0 thay đổi, không chồng `V2-76`.
- `git merge-tree --write-tree main HEAD`: rc=0, 0 conflict. `ivn.__file__` và `ImplantVNLib.__file__` đều nằm trong `AUDIT-V278` (cả `.venv` và `PythonSlicer`).

## 2. Tấn công đối kháng (script ở scratch, 898 ca `.venv`/NumPy 2.5.5 + 449 ca `PythonSlicer`/NumPy 1.26.4)
- **V274R P2-1 (bool NumPy):** `np.True_/np.False_/np.bool_` ở label/name/title/note/unit/display_value/threshold_label/value/threshold, cả backend pure-Python lẫn matplotlib (`.venv`; Slicer chỉ có pure-Python) → fail-closed 100%, 0 PDF/tệp tạm còn lại. `format_value(np.True_)="Có"`; `np.int8(1)`/`1` không bị coi là bool.
- **V274R P2-2 (nhãn hiển thị):** `nan/NaN/-nan/inf/-inf/+inf/infinity/True/False`, biến thể fullwidth (`ｎａｎ`, `Ｔｒｕｅ`, `－ｉｎｆ`), câu chứa literal, wrapper `__str__`, `float nan/inf`, `np.float*`, bytes/list/dict ở bar `label`, series `name`, `title`, `note`, `unit`, `x_label`, `y_label` → bị chặn 100%, chỉ ném `ReportPDFError`. Đối chứng: `None→"UNKNOWN"`, `label=None→"Mục #1"`, nhãn tiếng Việt/`≥` vẫn ra PDF (pure 5 KB, mpl 44 KB).
- **V277 P2-B (`implant_kind`):** `tapered/cylindrical/standard` giữ nguyên qua 5 vòng save/load, qua `CADCommandStack` undo/redo rồi save; 6-field cũ → `custom`; bool/None/int/rỗng/khoảng trắng/đường dẫn/`..`/list/fullwidth/xuống dòng/khóa thừa/thiếu `graft_type`/sửa tay không rehash → `SessionStateError` sạch (không exception lạ). `LOCAL_CLINIC_CBCT`: spoof kind lệch catalog_ref, `custom` với ref catalog, kind lạ (`patient-x`) đều bị từ chối ở cả save lẫn load.

## 3. Cổng tĩnh & test (`resource_guard`, `-n 1`)
`pytest` v2_78 + v2_74 + v2_69 + v2_77 + `test_session_state` + `test_v2_31_session_roundtrip`: **273 passed** (149 s). `AST_39_OK 3 3.9.10`; `check_portability` 0 vi phạm; `check_windows_readiness ivn slicer scripts` 266 tệp/0 finding; `check_wp_gate --wp V2-78 --base main` OK.

## 4. Phát hiện
- **P2-1** — Phiên clinic cũ (6-field) có `catalog_ref=REAL-*` nạp được thành `implant_kind="custom"` (load bỏ qua kiểm kind vì thiếu khóa), nhưng `save_session` lại bị từ chối "Loại implant không khớp catalog" → không lưu lại được cho tới khi chọn lại implant. Fail-closed, không lộ an toàn. Repro: `attack_sess.py` mục E cuối (fake catalog `REAL-4010`/`tapered`, bỏ khóa `implant_kind`, rehash, load rồi save). Đề xuất: suy kind từ catalog khi thiếu khóa, hoặc báo lỗi rõ ở load.
- **P3-1** — Lớp con `str` ghi đè `__str__` (`class SW(str): __str__=lambda s:"nan"`, nội dung "ok") qua `isinstance(value,str)` nên lọt cổng strict_display; matplotlib `Text` (và `str()`/f-string) hiển thị `nan`. Cần caller in-process cố ý, không có đường vào từ JSON/session; đề xuất `type(value) is str` hoặc `str.__str__(value)`.
- **P3-2** — Clinic: `catalog_ref=None` với kind thuộc bất kỳ mục catalog nào (`tapered`/`cylindrical`) được chấp nhận (chỉ kiểm tập kind, không gắn ref). Mức kiểm chứng: synthetic + fake catalog; các ca `real_lower`/`real_upper` trong test V2-78 chạy trong 273 pass (0 skip); audit không tự dựng lại luồng Slicer.

Mức kiểm chứng: synthetic/phantom + phiên mô phỏng; chưa nghiệm thu lâm sàng.
