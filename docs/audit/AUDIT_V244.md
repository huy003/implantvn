VERDICT: FAIL — P0: 0 · P1: 2 · P2: 3 (chưa đủ điều kiện merge `team/V2-44` lên `main` cho tới khi sửa P1-1 và P1-2)

# AUDIT-V244: kiểm chéo độc lập `team/V2-44` (`16cfc55`, nền `112f7aa`, đối chiếu `main` `74129d4`)

Ngày 15/12/2026. Thanh tra viên độc lập (Antigravity / Gemini — khác hãng với tác giả OpenAI `codex6`) thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244` (nhánh `team/AUDIT-V244`, HEAD `16cfc55b8fcbf996334343cc490e6cba0781a182`). Không sửa mã sản phẩm, không sửa `tests/`, `config/`, `scripts/`, không merge/push; chỉ bổ sung báo cáo kiểm toán này.

## 1. Phạm vi `git diff 112f7aa..HEAD` và tương thích `main` (`74129d4`)

- **Đường dẫn nạp `ivn`:** cả `.venv`, `PythonSlicer` 3.9.10 và `Slicer 5.8.1` đều nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/ivn/__init__.py`.
- **`git diff --stat 112f7aa..HEAD` (6 tệp, `+363 / -41` dòng):**
  - `M` [real_setup.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/ivn/real_setup.py) (`+52 / -9`, tổng 61 thay đổi)
  - `M` [reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/ivn/reg_p2v.py) (`+44 / -16`, tổng 60 thay đổi)
  - `A` [V2-44_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/outputs/agent_mailbox/to_claude/V2-44_DONE.md) (`+20`)
  - `M` [reg_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/slicer/ImplantVN/ImplantVNLib/logic/reg_step.py) (`+10 / -11`, tổng 21 thay đổi)
  - `M` [workflow_gate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py) (`+5 / -5`, tổng 10 thay đổi)
  - `A` [test_v2_44_core_hardening_p2.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/tests/test_v2_44_core_hardening_p2.py) (`+232`)
- **Bảo toàn phạm vi:** không chạm G1–G3 (`ivn/reg.py`, `ivn/frames.py`, `ivn/reg_stability.py`), `config/`, hay `tests/contracts/`.
- **Kiểm xung đột với `main` (`74129d47ceb3b11bd77d985e4eeda0695dc98d32`):** `git merge-tree --write-tree main HEAD` trả exit `0`, tree sạch `71b0156dadec4548be3c596a940798a44aa87984` (0 xung đột).

## 2. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1: 2 (chặn merge)**
  1. **P1-1 — `ivn/reg_p2v.py:114` áp sai dung sai trực giao máy `_SE3_TOL = 1e-9` lên tỷ lệ Umeyama của cặp mốc thô (`init_ios_mm` / `init_lps_mm`), làm hỏng chế độ khởi tạo bằng landmark trên mọi ca thật và mọi cặp mốc có nhiễu `>= 1e-6 mm` ([reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/ivn/reg_p2v.py#L107-L119)):**
     - `_rigid(t)` kiểm `‖RᵀR − I‖_F <= 1e-9` và `det(R) > 0` cho ma trận 4×4 `init_T_lps_from_ios` là chính xác. Tuy nhiên ở nhánh cặp mốc (`pose is None`), dòng 114 tái sử dụng `abs(scale - 1.) > _SE3_TOL` (`1e-9`) cho tỷ lệ Umeyama của `init_ios_mm`/`init_lps_mm` (tài liệu hàm L323 nêu rõ: *"from a pose or paired coarse landmarks"*).
     - **Phản ví dụ trực tiếp (hồi quy so với nền `112f7aa`):**
       - Trên 2 ca thật (`PythonSlicer`, `slicer_reg_fit_bite_check._pairs`):
         - `real_lower` FIT landmarks: `det=1.000000, scale=1.003110750, |scale-1|=3.111e-03, spread=0.641995` → `_initial`: **`REJECTED (Degenerate, scaled or reflected landmark seed)`**.
         - `real_upper` FIT landmarks: `det=1.000000, scale=0.999043590, |scale-1|=9.564e-04, spread=0.732066` → `_initial`: **`REJECTED (Degenerate, scaled or reflected landmark seed)`**.
       - Trên phantom `_problem(seed=44)` (6 mốc khởi tạo):
         - `noise_sd=0 mm`: `|s-1|=8.882e-16` → `OK (TRE=0.003933 mm)`.
         - `noise_sd=1e-6 mm` (1 nm — đúng bằng dung sai làm tròn `COINCIDENT_MM`): `scale=0.999999978, |s-1|=2.248e-08` → **`REJECTED`**, trong khi truyền cùng ma trận `reg._kabsch_se3` qua `init_T_lps_from_ios` hội tụ sạch `TRE=0.003933 mm`.
         - `noise_sd=0.05 / 0.3 / 0.5 mm`: `|s-1|=2.269e-03 / 1.217e-04 / 3.103e-03` → đều bị **`REJECTED`**, trong khi cùng `reg._kabsch_se3` hội tụ `TRE=0.003907 / 0.003928 / 0.003942 mm`.
       - Trên cung hàm 4 mốc 3D: `noise_sd=1e-6 mm` (`|s-1|=4.030e-09`) đến `0.5 mm` (`1.564e-03`) đều bị chặn.
     - **Yêu cầu khắc phục:** Giữ `_SE3_TOL = 1e-9` riêng cho `_rigid(t)` (ma trận 4×4), tách ngưỡng lệch tỷ lệ đối xứng cho cặp mốc khởi tạo `max(scale, 1.0 / scale) - 1.0 > max_scale_deviation` (kiểu `ivn/reg.py:536`) với tham số/mặc định đề xuất hợp lý (ví dụ `0.02` hoặc `0.03` có thể cấu hình; vẫn chặn chắc `0.95`/`1.05` có lệch `0.0526`/`0.0500` và chấp nhận mốc thô có nhiễu thực tế `0.1–0.5 mm` cùng `real_lower`/`real_upper`). Bổ sung test chấp nhận mốc thô có nhiễu + chặn `0.95`/`1.05`.
  2. **P1-2 — `workflow_gate.is_ai_actor` lọt 32/66 chuỗi AI/agent phản ví dụ (CamelCase + số, token đánh số không ở cuối chuỗi, dấu tách Unicode/định dạng vô hình/fullwidth) ([workflow_gate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py#L28-L35)):**
     - Đoạn mới `name = actor.strip().casefold().rstrip("0123456789")` gọi `.casefold()` trước `_is_ai(name)` nên phá hủy biên CamelCase trước khi cắt số, chỉ cắt chữ số ở cuối toàn chuỗi chứ không cắt theo từng token, và không chuẩn hóa NFKC / ký tự vô hình Unicode (`Cf`) / dấu tách Unicode (`—`, `–`, `‑`, `|`, `@`, `+`, `\`).
     - **Phản ví dụ trực tiếp lọt `is_ai_actor == False` (và duyệt được Bước 1 trong `WorkflowGate`):**
       - CamelCase + hậu tố số: `'localAssistant12'`, `'myCodex2'`, `'clinicCopilot3'`, `'helperOpus1'`, `'deskCodex6'`.
       - Token đánh số không nằm cuối chuỗi: `'codex6-audit'`, `'codex2_review'`, `'assistant2/user'`, `'copilot3.reviewer'`, `'llama2_doctor'`, `'deepseek3_clinician'`, `'haiku4_notes'`, `'codex2_clinician'`.
       - Ký tự tách Unicode / vô hình / fullwidth: `'ai—assistant'` (`\u2014`), `'ai–agent'` (`\u2013`), `'bs–ai'`, `'dr‑agent'` (`\u2011`), `'team|codex'`, `'dr@openai'`, `'user+agent'`, `'user\\claude'`, `'\u200bai'`, `'ai\u200b'`, `'a\u200bi'`, `'\ufeffai'`, `'\u200bagent'`, `'codex\u200c'`, `'ＡＩ'`, `'ａｇｅｎｔ'`, `'Aİ'`, `'codex²'`, `'ai①'`.
     - **Yêu cầu khắc phục:** Chuẩn hóa NFKC và loại ký tự định dạng/vô hình Unicode (`unicodedata.category(c) == "Cf"`), tách biên CamelCase trước khi `casefold()`, tách token theo mọi ký tự phân tách Unicode/ký hiệu (`—`, `–`, `‑`, `|`, `@`, `+`, `\`, v.v.), và kiểm tra từng token cả nguyên bản lẫn sau khi cắt chữ số cuối token, đồng thời giữ 0 false positive cho toàn bộ tên bác sĩ Việt/quốc tế (`BS. Nguyễn Văn Ái`, `BS. Trần Thị Mai`, `BS-01`, `Dr. A1`, `Dr. Mai12`, `BAC-SI-TAI-MAY`).

- **P2: 3 (ghi chú kỹ thuật, không chặn độc lập nhưng nên xử lý kèm khi sửa P1)**
  1. **P2-1 — Chênh lệch đồng bộ giữa `workflow_gate.is_ai_actor`, `ivn/decision/model.py:_is_ai` và `ivn/review.py:57`:** `ivn/decision/model.py:_is_ai` vẫn trả `False` cho `'desk_AgEnt'`, `'codex2'`, `'Assistant12'`, `'CLaUdE'`, `'GeMiNi'`, `'CoDeX'`, `'aI'`, `'  codex2  '` (ảnh hưởng trực tiếp tới [options.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/ivn/options.py#L158) gọi `_is_ai(ev.get("by"))` không qua allowlist `config/reviewers.json`). `ReviewGraph.transition` ([review.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/ivn/review.py#L57)) vẫn chỉ chặn `by == "ai" or by.startswith("agent")`, nên gọi trực tiếp `ReviewGraph.transition(..., "approved", by=...)` lọt `'AI'`, `'Claude'`, `'codex'`, `'ai-assistant'`, `'Agent12'`, `'system'` (nằm ngoài phạm vi diff V2-44).
  2. **P2-2 — Biến dạng dị hướng có `scale == 1.0` và mốc trùng trong `init_ios_mm`/`init_lps_mm` ([reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/ivn/reg_p2v.py#L112-L118)):** Kiểm tra duy nhất tỷ lệ đẳng hướng Umeyama không chặn kéo giãn dị hướng bù trừ: trên 6 đỉnh đối xứng qua `diag(1.5, 0.5, 1.0)`, `det=1.000000`, `scale=1.000000000000`, `spread=0.667` → `_initial` chấp nhận dù sai số Kabsch `RMS=4.082 mm`. Ngoài ra `reg_p2v._pairs` không kiểm `distinct_point_mask`, nên cặp 4 mốc chứa 1 dòng lặp vẫn qua `_initial`.
  3. **P2-3 — Rủi ro `PermissionError` trên Windows khi dọn `.bak` của tệp chỉ đọc (`0o444`) ([real_setup.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/ivn/real_setup.py#L288-L304)):** `shutil.copystat(path, backups[path])` sao chép bit chỉ đọc `0o444` sang tệp sao lưu `.ivn-*.bak` (xác nhận trực tiếp bằng probe 3F: `.bak` mang mode `0o444`). Trên POSIX việc `tmp.unlink(missing_ok=True)` trong `finally` vẫn chạy được, nhưng trên Windows `unlink()` tệp mang cờ `FILE_ATTRIBUTE_READONLY` ném `PermissionError` (có thể che lỗi gốc và để sót `.bak`). Nên gỡ cờ chỉ đọc trước khi `unlink()` hoặc chỉ sao chép thuộc tính khi khôi phục.

## 3. Xác minh chi tiết từng hạng mục & Đối chiếu BSR / OSS

1. **`workflow_gate.is_ai_actor`:**
   - 7/7 phương thức đột biến bác sĩ (`begin_review`, `approve_step(str/int)`, `reject_step`, `mark_clinician_edited`, `record_placement_edit`, `record_ai_restore`) chặn `'codex2'` trước khi sửa `ReviewGraph` (log bất biến).
   - 0 false positive trên 27 tên bác sĩ hợp lệ (`BS. Nguyễn Văn Ái`, `BS. Trần Thị Mai`, `BS. Lê Hoàng Hải`, `BS. Phạm Minh Tài`, `BS. Vũ Quang Thái`, `BS. Đỗ Khải`, `BS. Bùi Hoài Nam`, `bs_nguyen_van_a`, `dr.linh`, `BS-01`, `Dr. A1`, `Dr. Mai12`, `BAC-SI-TAI-MAY`, `SYNTHETIC-REVIEWER-1`, v.v.).
   - Không đạt yêu cầu chống lọt chuỗi AI/agent do **P1-2** (32/66 mẫu lọt).
2. **`ivn/reg_p2v.py`:**
   - Đạt phần kiểm ma trận `_rigid`: 12/12 ma trận lỗi (`scale 0.95/1.05/1+1e-8/1+4e-10`, phản xạ `det=-1`, ma trận 0/rank 2, shear `1e-8`, hàng cuối `[0,0,0,2]`, `NaN`, `Inf`) đều bị chặn tại `_initial`.
   - Đạt phần khử trùng IOS & `MIN_IOS_POINTS = 7`: 6 điểm lặp 20 lần (ở `0`, `5e-7`, `1e-6 mm` và nhiễu đều `±2.5e-7 mm`) bị rút về 6 mẫu và chặn trước `_spread`; `distinct_point_mask(empty)` trả mảng rỗng `(0,) bool` không crash.
   - Đạt bất biến `SE(3)` + hoán vị + lặp + nhiễu `4e-7 mm`: `max |ΔT| = 8.678e-08`, `|det(R)-1| < 1e-12`; đổi `heldout_lps_mm + 500 mm` giữ nguyên từng bit `T_lps_from_ios` và `information_matrix`.
   - Không đạt nhánh landmark `_initial` do **P1-1**.
3. **`ivn/real_setup.py`:**
   - Đạt toàn bộ 7 kịch bản nguyên tử / hoàn tác trên macOS: lỗi `PermissionError` / `OSError(ENOSPC)` / `KeyboardInterrupt` ở `os.replace` thứ 2 hoàn nguyên đúng byte gốc + quyền `0o640` + 0 tệp rác; cả 2 tệp mới đều bị xóa sạch khi lỗi lần 2; symlink tương đối và symlink treo (`dangling`) được khôi phục nguyên trạng; lỗi kép (cả `replace` thứ 2 lẫn `replace` hoàn tác cùng lỗi) giữ lại `.bak` nguyên vẹn để phục hồi thủ công; lỗi quyền thật trên thư mục chỉ đọc `0o555` dừng ở pha staging không ghi tệp nào; `write_templates` hoàn tác sạch khi lỗi lần 2. Lưu ý **P2-3** cho Windows.
4. **`slicer/ImplantVN/ImplantVNLib/logic/reg_step.py`:**
   - Đạt hoàn toàn (0 lỗi): `_unpicked` loại đúng mọi điểm `<= 1e-6 mm` (quét `0, 1e-12, 1e-10, 1e-8, 1e-7, 5e-7, 9.99e-7, 1e-6 mm` tại cả gốc tọa độ lẫn tọa độ CBCT LPS `(-120.5, 85.3, -42.7) mm`, và sai số vòng xoay cứng `3.481e-14 mm`), giữ nguyên điểm thật `> 1e-6 mm` (`1.01e-6, 1e-5, 2e-5, 1e-4 mm` — 0 loại nhầm).
   - Tránh crash mảng rỗng: `_unpicked(empty, held)` trả `(0,) bool`, `refine_p2v` khi loại hết đỉnh ném đúng `RegistrationError: Không đủ điểm IOS để tinh chỉnh 6 bậc tự do`.
   - Zero data leakage đã xác minh trên cả phantom (`landmark`, `crown`, `propose_auto_registration`: `TRE clean=9.215e-07`, đổi `eval_cbct + [2, -1, 0.5]` cho `T_ios_to_cbct` và `fit_rms=1.477e-14` trùng bit, `TRE=2.291287` khớp lý thuyết `2.291288`) lẫn 2 ca thật `real_lower` & `real_upper` trong `PythonSlicer`.
5. **Đối chiếu BSR (`/Users/dinhphuhuy/Desktop/blue`) & OSS (`/Users/dinhphuhuy/Desktop/implant/opensource`):**
   - Xác thực khớp các trích dẫn `V2-44_DONE.md`: `R_D_bspcad_L3.md §3`, `functions.sqlite` (`BlueSkyPlan.exe_7427C8405226`: `140ed9ab0` = `geometry::VNSPositionFittingAlg` / `VNSSimpleFitter`, `140eda090` = Rodrigues 6-DOF, `140b6f860` = `JawMeshFitting`), `BlueSkyPlan4_wizard.xml`, `SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py` (L218–223 spread ratio, L611–619 Procrustes SVD `det(R)<0`, L756–764 `cKDTree`), `Dental-CBCT-Viewer/src/core/registration.ts` (L108–151 Kabsch Horn/Jacobi, L242–263 nearest grid).

## 4. Kết quả thực thi nguyên văn (qua `resource_guard.py`)

1. **Pytest (`.venv`, `resource_guard.py --kind python --wait`, `-q -n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`):**
   - `tests/test_v2_44_core_hardening_p2.py tests/test_v2_23_reg_p2v.py tests/test_v2_16_real_setup.py slicer/ImplantVN/tests/` (bao gồm `test_v2_15_clinic_import.py`, `test_v2_36_reg_fit_bite_ui.py`, `test_reg_step.py`, `test_v2_27_reg_dragger_p2v_ui.py`, v.v.):
     → **`830 passed, 4 skipped, 3 warnings in 128.66s (0:02:08)`** (exit `0`).
2. **`PythonSlicer` 3.9.10 & `Slicer 5.8.1` (`resource_guard.py --kind slicer --wait`, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):**
   - `PYTHON_SLICER_IVN: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244/ivn/__init__.py`
   - Bù bài VTK bị skip trên `.venv`: **`PYTHON_SLICER_VTK_TEST_PASS`**
   - Probe ca thật `probe_v244_slicer.py`:
     - `[real_lower] REAL FIT landmarks -> det=1.000000, scale=1.003110750, |scale-1|=3.111e-03, spread=0.641995 -> _initial: REJECTED (Degenerate, scaled or reflected landmark seed)`
     - `[real_lower] ICP leaks=[(0, 0)] TRE_r=0.451600 | P2V n=4000 leak=0 same_sample=True same_pose_exact_vs_round=True same_pose_cbct_shift=True p2v_rms=0.340266`
     - `[real_upper] REAL FIT landmarks -> det=1.000000, scale=0.999043590, |scale-1|=9.564e-04, spread=0.732066 -> _initial: REJECTED (Degenerate, scaled or reflected landmark seed)`
     - `[real_upper] ICP leaks=[(0, 0)] TRE_r=0.397133 | P2V n=4000 leak=0 same_sample=True same_pose_exact_vs_round=True same_pose_cbct_shift=True p2v_rms=0.323995`
   - `PythonSlicer scripts/slicer_reg_fit_bite_check.py` (exit `0`):
     - `real_lower`: `FIT 4/4, HELD-OUT 2/2, TRE (RMS) 0.451601 mm, FIT RMS 0.246102 mm, surface RMS 0.417202 mm, gates ('target_coverage_ratio', 'reference_tooth_count', 'translation_dispersion')`
     - `real_upper`: `FIT 4/4, HELD-OUT 2/2, TRE (RMS) 0.397134 mm, FIT RMS 0.497619 mm, surface RMS 0.400046 mm, gates ('target_coverage_ratio', 'reference_tooth_count', 'icp_run_failed', 'no_successful_run', 'stability_not_converged')`
   - `Slicer 5.8.1 scripts/slicer_reg_fit_bite_check.py` (exit `0`):
     - `[V2-36] real_lower PASS FIT, HELD-OUT, blocked bite/SHOT, stale Undo/Open/step, graph` (`TRE (RMS) 0.451601 mm, FIT RMS 0.246102 mm, surface RMS 0.417202 mm`)
     - `[V2-36] real_upper PASS FIT, HELD-OUT, blocked bite/SHOT, stale Undo/Open/step, graph` (`TRE (RMS) 0.397134 mm, FIT RMS 0.497619 mm, surface RMS 0.400046 mm`)
     - `[V2-36] PASS case switch and scene close`
   - `Slicer 5.8.1 scripts/slicer_reg_drag_check.py` (exit `0`):
     - `[V2-27] real_lower PASS drag, rollback, deferred parent detach, pivot, P2V, graph unchanged. Relative TRE 0.696112 -> 0.049571 mm, P2V RMS 0.345374 mm`
     - `[V2-27] real_upper PASS drag, rollback, deferred parent detach, pivot, P2V, graph unchanged. Relative TRE 0.853818 -> 0.093154 mm, P2V RMS 0.316796 mm`
     - `[V2-27] scene close PASS`
3. **Cổng tĩnh:**
   - `scripts/check_portability.py` → `OK: 0 portability violations found.`
   - `scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"` → `Windows readiness: 255 files, 0 findings (advisory)`
   - `scripts/check_wp_gate.py --repo "$PWD" --wp V2-44 --base 112f7aa` → `OK: WP V2-44 passed anti-shortcut & anti-overfit gate.`
   - `scripts/check_wp_gate.py --repo "$PWD" --wp V2-44 --base main` → `OK: WP V2-44 passed anti-shortcut & anti-overfit gate.`

## 5. Ranh giới đã kiểm vs chưa kiểm

- **Đã kiểm:** diff `112f7aa..HEAD`, `git merge-tree --write-tree main HEAD`, toàn bộ 4 hạng mục V2-44 qua probe phản ví dụ độc lập trên `.venv` (Python 3.14) và `PythonSlicer` (3.9.10), 830 test `pytest` + bù VTK trong `PythonSlicer`, `Slicer 5.8.1` Qt/MRML headless trên `real_lower` và `real_upper` (`slicer_reg_fit_bite_check.py`, `slicer_reg_drag_check.py`), đối chiếu nguồn BSR (`R_D_bspcad_L3.md`, `functions.sqlite`, `BlueSkyPlan4_wizard.xml`) và OSS (`AREG_IOSCBCT.py`, `Dental-CBCT-Viewer`), và 3 cổng tĩnh.
- **Chưa kiểm:** không chạy trên máy trạm Windows thật (nên rủi ro P2-3 `unlink` tệp `.bak` chỉ đọc trên NTFS mới là phân tích tĩnh + xác nhận mode `0o444` trên macOS), không chạy full toàn bộ `tests/` toàn repo ngoài nhóm liên quan + `slicer/ImplantVN/tests/`, chưa nghiệm thu lâm sàng (mốc trên `real_lower`/`real_upper` mang nhãn `ESTIMATED`).
