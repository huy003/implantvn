VERDICT: PASS — P0: 0 · P1: 0 · P2: 4 (không chặn merge)

# AUDIT-V245: kiểm chéo độc lập khác hãng `team/V2-45` (`c93fb60`, gốc `112f7aa`)

Ngày 15/12/2026. Thanh tra viên độc lập khác hãng (**Gemini 4 Neon Extra** kiểm chéo **Anthropic Claude Sonnet 5.5 High**) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245` (nhánh `team/AUDIT-V245` từ `team/V2-45` `c93fb6070c6614da1e7190049d2b4b1368dd10ec`, merge-base với `main` tại `112f7aaeb872a5d25deb2d16d2ed3e3c4d8741e4`). Không sửa bất kỳ tệp sản phẩm hoặc test nào; chỉ đọc `AGENTS.md`, `V2-45_DONE.md`, kiểm tra toàn bộ diff, chạy probe phản ví dụ độc lập trên cả `.venv` (Python 3.14.6) và `PythonSlicer` (Python 3.9.10), chạy kiểm thử hồi quy, static gates, `PythonSlicer`, và `Slicer 5.8.1` Qt/MRML headless trên `real_lower` + `real_upper`, rồi ghi và commit duy nhất tệp báo cáo này trên `team/AUDIT-V245`.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python 3.14.6, `PythonSlicer` 3.9.10, `Slicer 5.8.1` Qt/MRML headless trên 2 ca mẫu tại chỗ `real_lower` và `real_upper` qua `IMPLANTVN_DEMO_BUNDLE_DIR`, kèm probe tổng hợp). Chưa chạy trên máy trạm Windows thật, chưa chạy lại toàn bộ `tests/` toàn repo ngoài 6 tệp yêu cầu, và chưa nghiệm thu lâm sàng.

## 1. Phạm vi diff và tương thích `main`

- **Đường dẫn nạp `ivn`:** cả `.venv` (`PYTHONPATH="$PWD"`), `PythonSlicer` 3.9.10 và `Slicer 5.8.1` đều nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/ivn/__init__.py`.
- **Kiểm tra cú pháp Python 3.9 (`ast.parse` trên `PythonSlicer` 3.9.10 & `.venv` 3.14.6):** PASS toàn bộ 6 tệp Python sửa/thêm.
- **Phạm vi `git diff --stat main...HEAD` (`112f7aa..c93fb60`, đúng 7 tệp, `+337 / -8` dòng, 0 sửa đổi ngoài phạm vi):**
  - `A` [V2-45_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/outputs/agent_mailbox/to_claude/V2-45_DONE.md) (`+14`)
  - `M` [real_segmentation.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py) (`+13 / -1`)
  - `M` [implant_edit.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py) (`+1 / -1`)
  - `M` [multi_implant_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py) (`+11 / -1`)
  - `M` [sinus_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py) (`+18 / -5`)
  - `M` [tooth_seg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/tooth_seg_panel.py) (`+2`)
  - `A` [test_v2_45_cache_and_panel_guards.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/tests/test_v2_45_cache_and_panel_guards.py) (`+278`)
- **Tương thích `main` hiện tại (`2c8a3a4`, sau V2-48):** `git merge-tree --write-tree main HEAD` tạo tree `77321ce11455abad51bdabe3ceb748a03b394f58` sạch không xung đột; `git diff --name-only main..77321ce...` khớp chính xác 7 tệp nêu trên.

## 2. Xác minh checklist & probe phản ví dụ độc lập

Probe độc lập ngoài repo chạy thành công trên cả `.venv` (Python 3.14.6) lẫn `PythonSlicer` (Python 3.9.10):

1. **`real_segmentation.py` (`BSP-M3-03`, [real_segmentation.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py#L192-L246)):**
   - Cả `load_segmentation()` và `_legacy_cache()` đều gọi `_model_version(meta)` trước khi truy cập cache hoặc khởi tạo `SegRunnerConfig`.
   - Với đủ 10 dạng `model_version` xấu (thiếu khóa, `None`, `""`, `"   "`, `"\t\n "`, `123`, `True`, `False`, `[]`, `{}`), cả hai hàm đều fail closed bằng `RealSampleError` chứa thông điệp `model_version` (không bao giờ `KeyError`, không bao giờ tin cache cũ).
   - Xác nhận cả ba đường hợp lệ đều nạp sạch: roundtrip cache mới (`run_real_segmentation` → `load_segmentation`), roundtrip `_legacy_cache` (không có `seg_input_sha256` / source fields, có `seg_cache/<digest>.npz` + `.meta.json` khớp), và 2 bundle ca mẫu thật `real_lower` / `real_upper` tại `IMPLANTVN_DEMO_BUNDLE_DIR`.
   - Ghi nhận biên phòng thủ NUL-byte & non-dict root ở **P2-2**.
2. **`multi_implant_panel.py` (`AUDIT-V224 P2-2`, [multi_implant_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py#L191-L208)):**
   - `_sync()` gọi `_catalog_ready()` và tắt `add_button` cho: `catalog is None`, non-dict (`42`, `"catalog"`, `[]`, `object()`), `{}`, `items` rỗng/thiếu/`None`, `components` rỗng/thiếu/`None`, `components` không có `"sleeve"` (hoặc chứa phần tử non-dict), và `count >= 6` (`count=5` bật, `count=6/7` tắt).
   - Bật bình thường với catalog hợp lệ (`multi.simulation_catalog()` và dict đủ `items` + `sleeve`).
   - `_guard()` giữ nguyên cơ chế fail-closed: không gọi `action` khi `active() == False`; bắt ngoại lệ khi `active() == True`, gọi `invalidate()` và đặt trạng thái `"BLOCKED · ..."`.
   - Ghi nhận biên phòng thủ trên dict có trường `items`/`components` kiểu hỏng tổng hợp ở **P2-1**.
3. **`tooth_seg_panel.py` (`AUDIT-V230 P2-1`, [tooth_seg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/tooth_seg_panel.py#L132-L146)):**
   - Khi `node is None` hoặc `node.GetScene() is None` (cả node sở hữu `_owned_seeds` lẫn node ngoài đã rời cảnh), `_sync()` đưa `node = None` trước khi đọc số mốc (`GetNumberOfDefinedControlPoints()` gọi `0` lần), tắt `run_button` và `undo_button`, bật `place_button` (`"Đặt mốc đích"`), và đặt `seed_info = "Chưa có mốc đích"`.
   - Khi `node` còn sống trong cảnh (sở hữu hoặc ngoài panel, và khi `future` đang chạy), hành vi giữ nguyên chính xác.
4. **`sinus_panel.py` (`AUDIT-V234 P2-1/2`, [sinus_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py#L80-L90), [L164-L180](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py#L164-L180), [L428-L438](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py#L428-L438)):**
   - Nhánh dự phòng `ImportError` (không có `ctk`) dựng `qt.QGroupBox` và gọi `_set_draft_collapsed(True)`. Probe với cả 3 kiểu widget giả lập (`class` thường, `__slots__` cấm gán `.collapsed`, và `@property collapsed` chỉ đọc): `__init__()`, `_draft_collapsed()` (luôn `True`), `_set_draft_collapsed()`, `_reset_fields()`, `_toggle_draft()`, và `refresh()` đều chạy không lỗi và giữ ẩn mốc `direction`.
   - `register_sinus_step → get_bone()` trả `None` khi `bundle is None` (không gọi `is_real_case()`), khi `bundle.masks is None`, hoặc khi thiếu khóa xương tương ứng trên cả nhánh ca thật lẫn giả lập; `SinusPanel.run_graft()` gọi `sinus_step.plan_ridge_graft(..., None, ...)` và fail closed sạch (`ValueError` → `"Ghép sống hàm BLOCKED • ..."`, `graft_result is None`, `_graft_preview is None`).
   - Ghi nhận bất đối xứng nhỏ `bundle.masks` vs `getattr(bundle, "masks", None)` ở **P2-4**.
5. **`implant_edit.py` (`AUDIT-V228 P2-1`, [implant_edit.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py#L192-L204)):**
   - `_drop_multi()` kiểm `if box is not None and hasattr(box, "collapsed"):` nên xử lý sạch `SimpleNamespace()`, lớp `__slots__ = ()` không có `.collapsed`, và `None` mà không ném `AttributeError`, vẫn đặt `multi_panel = None`, tháo widget khỏi `multi_layout`, và gọi `panel.dispose()` đúng 1 lần.
   - Ngăn có `.collapsed = False` (gồm cả mô phỏng tín hiệu đồng bộ `toggled → _refresh_multi()`) vẫn gập về `True` và `dispose()` đúng 1 lần.
   - Ghi nhận biên mock gán trùng trạng thái ở **P2-3**.

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 4 (ghi chú kỹ thuật phòng thủ trên đầu vào hỏng tổng hợp / stub và phạm vi kiểm chứng, không chặn merge)**
  1. **P2-1 ([multi_implant_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py#L191-L199)):** `_catalog_ready()` chưa kiểm kiểu tập hợp cho `items` và `components` (`isinstance(..., (list, tuple))` và phần tử `items` là `dict`). Trên dict hỏng tổng hợp, `{"items": 123, ...}` hoặc `{"components": 123}` làm `_sync()` ném `TypeError`, còn `{"items": "corrupt", ...}` / `{"items": [None], ...}` / `{"items": {"a": 1}, ...}` làm `len(items) > 0` trả `True` (nhấn `add_button` vẫn fail closed qua `_guard` → `BLOCKED`). Không thể xảy ra trong Slicer thật vì `_kit_changed()` chỉ gán `None`, `simulation_catalog()`, hoặc `local_catalog()` (đã qua `ivn.real_setup.validate_catalog()`).
  2. **P2-2 ([real_segmentation.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py#L192-L241)):** `_model_version()` chưa loại ký tự NUL (`"\x00"`), khác với `ivn.seg_runner._normalize_required_str()`. Với `model_version="fake\x00x"` giả lập, `_legacy_cache()` ném `SegmentationError` từ `SegRunnerConfig(...)` (dòng 213, ngoài khối `try/except SegmentationError` dòng 216) thay vì `RealSampleError` (vẫn fail closed), còn nhánh mới trên cặp `seg_meta.json` + `manifest.json` tự tạo cùng khớp SHA-256 sẽ chấp nhận chuỗi chứa NUL (không thể sinh ra từ `run_real_segmentation()`). Ngoài ra, ở dòng 239 có sẵn trước V2-45, nếu gốc JSON của `seg_meta.json` không phải `dict` (`[]`, `null`, `"str"`), `meta.get("review_status")` ném `AttributeError` trước `_model_version(meta)` (vẫn fail closed).
  3. **P2-3 ([implant_edit.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py#L197-L198)):** `_drop_multi()` đã chặn `AttributeError` bằng `hasattr(box, "collapsed")`, nhưng vẫn gán `box.collapsed = True` không kiểm `not box.collapsed`. Với `ctk.ctkCollapsibleButton` thật của Slicer 5.8.1 điều này vô hại (không phát lại `toggled`); chỉ mock tùy biến tự gọi `_refresh_multi()` trên mọi phép gán trùng trạng thái khi `allowed=False` (ngữ cảnh ghi chú gốc `AUDIT-V228 P2-1`) vẫn gặp `RecursionError`.
  4. **P2-4 ([sinus_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py#L432-L437) & phạm vi nền tảng):** Trong `register_sinus_step → get_bone()`, nhánh giả lập dùng `getattr(bundle, "masks", None)` còn nhánh ca thật truy cập trực tiếp `bundle.masks` (dòng 434), gây `AttributeError` trên stub `SimpleNamespace` thiếu thuộc tính `masks` dù an toàn với `RealSampleBundle` thật. Kiểm chứng thực hiện trên macOS; chưa chạy máy trạm Windows thật, chưa chạy lại toàn bộ `tests/` toàn repo và chưa nghiệm thu lâm sàng.

## 4. Lệnh kiểm chứng và kết quả nguyên văn

Tất cả lệnh chạy trong `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245`:

1. **Đường dẫn `ivn` & Probe phản ví dụ độc lập (`.venv` 3.14.6 & `PythonSlicer` 3.9.10):**
   - `.venv`: `PYTHON: 3.14.6 ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/ivn/__init__.py` → `[0] AST parse OK`, `[1] Valid modern + valid legacy cache roundtrip PASS`, `[1] Real demo bundles real_lower & real_upper load_segmentation PASS`, `[2] MultiImplantPanel core + _guard checks PASS`, `[3] ToothSegPanel._sync checks PASS`, `[4] SinusPanel fallback QGroupBox & get_bone checks PASS`, `[5] ImplantEditPanel._drop_multi checks PASS`, `=== ALL COUNTEREXAMPLE PROBES COMPLETE ===` (exit `0`).
   - `PythonSlicer`: `PYTHON: 3.9.10 ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/ivn/__init__.py` → cùng kết quả PASS trên toàn bộ 5 phân hệ (exit `0`).

2. **Pytest (`.venv`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-q -n 1`):**
   - `PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1 tests/test_v2_45_cache_and_panel_guards.py slicer/ImplantVN/tests/test_real_sample.py slicer/ImplantVN/tests/test_v2_24_multi_implant_ui.py slicer/ImplantVN/tests/test_v2_28_implant_edit_new_guard.py slicer/ImplantVN/tests/test_v2_30_tooth_seg_ui.py slicer/ImplantVN/tests/test_v2_34_sinus_lift_graft_ui.py`
   - Kết quả nguyên văn: `128 passed in 9.24s` (exit `0`).

3. **`PythonSlicer` 3.9.10 (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD" IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):**
   - `scripts/slicer_sinus_graft_check.py` (exit `0`):
     - `[V2-34] /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/ivn/__init__.py`
     - `[V2-34] real_lower simulated platform BONE graft=12.998 mm3`
     - `[V2-34] real_lower PythonSlicer demo pose graft=19.372 mm3, 2 UNKNOWN/BLOCKED`
     - `[V2-34] real_upper PythonSlicer demo pose graft=19.572 mm3, 2 UNKNOWN/BLOCKED`
   - `scripts/slicer_multi_implant_check.py` (exit `0`):
     - `3.9.10 ... /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/ivn/__init__.py`
     - `[V2-24] real_lower PASS blocked=True sinus_unknown=False edge=9.45808 angle=6.00 sleeve=8.42691 faces=12520 closed=1 Euler=2`
     - `[V2-24] real_upper PASS blocked=True sinus_unknown=True edge=9.45808 angle=6.00 sleeve=8.42691 faces=9532 closed=1 Euler=2`

4. **`Slicer 5.8.1` Qt/MRML headless (`--no-splash --no-main-window --additional-module-paths "$PWD/slicer/ImplantVN" --python-script ...`, tổng `10m7s`, exit `0` cả 3 script):**
   - `scripts/slicer_sinus_graft_check.py`:
     - `[V2-34] /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V245/ivn/__init__.py`
     - `[V2-34] real_lower graft=[9.382, 10.453] mm3 support=possible_void Euler=2 self-int=0 invalid inputs BLOCKED`
     - `[V2-34] real_upper 2 air seeds + crest, RBH UNKNOWN, lift BLOCKED`
     - `[V2-34] step, case, ReviewGraph and Clear(0) PASS`
   - `scripts/slicer_multi_implant_check.py`:
     - `[V2-24] real_lower PASS blocked=True sinus_unknown=False edge=9.45808 angle=6.00 sleeve=8.42691 faces=12520 closed=1 Euler=2`
     - `[V2-24] real_lower Qt/MRML PASS drag, cancel, kit, case, ReviewGraph unchanged`
     - `[V2-24] real_upper PASS blocked=True sinus_unknown=True edge=9.45808 angle=6.00 sleeve=8.42691 faces=9532 closed=1 Euler=2`
     - `[V2-24] real_upper Qt/MRML PASS drag, cancel, kit, step, ReviewGraph unchanged`
   - `scripts/slicer_tooth_seg_check.py`:
     - `[V2-30] real_lower R46 ESTIMATED 465.880 mm3 void=0.256 faces=27532 Euler=2 self_intersections=0`
     - `[V2-30] real_lower PASS Qt/MRML cancel, seed, FDI, selector, step, case, ReviewGraph unchanged`
     - `[V2-30] real_upper R24 ESTIMATED 482.215 mm3 void=0.000 faces=9380 Euler=2 self_intersections=0`
     - `[V2-30] real_upper PASS Qt/MRML cancel, seed, FDI, selector, step, scene, ReviewGraph unchanged`

5. **Portability, Windows Readiness & WP Gate:**
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py`
     → `OK: 0 portability violations found.` (exit `0`)
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"`
     → `Windows readiness: 255 files, 0 findings (advisory)` (exit `0`)
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --repo "$PWD" --wp V2-45 --base main`
     → `OK: WP V2-45 passed anti-shortcut & anti-overfit gate.` (exit `0`)
