VERDICT: PASS — P0: 0 · P1: 0 · P2: 3 (đủ điều kiện merge `team/V2-44` lên `main`)

# AUDIT-V244R: tái kiểm chéo độc lập `team/V2-44` (`7df4904`, sau sửa `AUDIT_V244` tại `35991d2`, nền `112f7aa`, đối chiếu `main` `e47a0d7`)

Ngày 15/12/2026. Thanh tra viên độc lập (Antigravity / Gemini — khác hãng với tác giả OpenAI `codex6`/`codex8`) thực hiện tái kiểm chéo trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244R` (nhánh `team/AUDIT-V244R`, HEAD `7df4904cc6ee911433ee3dcbf691d4636801246e`). Không sửa mã nguồn, `tests/`, `config/`, hay `scripts/`; không merge/push; chỉ commit duy nhất báo cáo kiểm toán này.

## 1. Phạm vi diff, tương thích `main` và cú pháp Python 3.9

- **Đường dẫn nạp `ivn`:** cả `.venv`, `PythonSlicer` 3.9.10 và `Slicer 5.8.1` đều nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244R/ivn/__init__.py`.
- **`git diff --name-status 35991d2..7df4904` (đúng 5 tệp bản vá sau `AUDIT_V244`):**
  - `M` [real_setup.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244R/ivn/real_setup.py)
  - `M` [reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244R/ivn/reg_p2v.py)
  - `M` [V2-44_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244R/outputs/agent_mailbox/to_claude/V2-44_DONE.md)
  - `M` [workflow_gate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244R/slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py)
  - `M` [test_v2_44_core_hardening_p2.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244R/tests/test_v2_44_core_hardening_p2.py)
- **`git diff --name-status 112f7aa..HEAD` (toàn WP V2-44):** 5 tệp trên + `M` [reg_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244R/slicer/ImplantVN/ImplantVNLib/logic/reg_step.py) (từ `16cfc55`, giữ nguyên sạch) + `A` [AUDIT_V244.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244R/docs/audit/AUDIT_V244.md) (từ `35991d2`).
- **Bảo toàn phạm vi cấm:** không chạm G1–G3 (`ivn/reg.py`, `ivn/frames.py`, `ivn/reg_stability.py`), `ivn/review.py`, `ivn/decision/model.py`, `config/`, hay `tests/contracts/`.
- **Kiểm xung đột với `main` (`e47a0d772bc8653feca0eceb62e931db0cd5e493`):** `git merge-tree --write-tree main HEAD` trả exit `0`, tree sạch `5e7e57cc4e4c05b32cac77d16cccc226e29bcb5b` (0 xung đột).
- **Tương thích Python 3.9:** `ast.parse(..., feature_version=(3, 9))` PASS trên toàn bộ 5 tệp Python đã sửa (`real_setup.py`, `reg_p2v.py`, `reg_step.py`, `workflow_gate.py`, `test_v2_44_core_hardening_p2.py`) và chạy import/thực thi trực tiếp trong `PythonSlicer` 3.9.10 (`PYTHON_SLICER_PY39_IMPORTS_OK`).

## 2. Xác minh đóng toàn bộ phát hiện vòng 1 (`AUDIT_V244`) & Thử phá độc lập ngoài pytest

1. **`P1-1` & `P2-2` (`ivn/reg_p2v.py`) — ĐÃ ĐÓNG HOÀN TOÀN:**
   - **Biên tỷ lệ toàn cục (`max(s, 1/s) - 1 <= 2.5%`):** trên 6 đỉnh đối xứng xoay `R(23°, -17°, 41°)` + tịnh tiến `[15, -32, 8]`, `1.0249` và `1/1.0249` được chấp nhận (`‖RᵀR−I‖F <= 1e-9`), còn `1.0251`, `1/1.0251`, `0.95`, `1.05` bị chặn `RegistrationError`.
   - **Biên từng cạnh (`<= 3%`):** kéo 1 trục theo `1.0299` và `1/1.0299` (giữ tỷ lệ toàn cục `<= 2.5%`) được chấp nhận; `1.0301` và `1/1.0301` bị chặn `RegistrationError`.
   - **Biến dạng dị hướng bù trừ (`diag(1.5, 0.5, 1.0)` với `s = 1.000000000000`):** bị chặn `RegistrationError: Distorted landmark seed`.
   - **Phản chiếu `det < 0`:** bị chặn `RegistrationError: Degenerate, scaled or reflected landmark seed`.
   - **Mốc trùng `<= 1e-6 mm` (`_pairs`):** bị chặn ở cả 3 trường hợp (chỉ IOS, chỉ LPS, cả hai) tại `delta = 0, 5e-7, 1e-6 mm`; khoảng cách `1.01e-6 mm` vẫn được chấp nhận.
   - **Giữ chặt `SE(3)` `<= 1e-9` cho ma trận 4×4 `_rigid(t)`:** 5/5 ma trận lỗi (`scale 1+4e-10`, `1.001`, phản xạ `det=-1`, shear `1e-8`, suy biến rank 2) vẫn bị chặn ngay tại `_initial`.
   - **Hội tụ với mốc thô có nhiễu trên `_problem(seed=44)`:** `noise_sd = 1e-6 / 1e-4 / 0.01 / 0.05 / 0.1 mm` (`max_edge = 0.0000% .. 1.9729%`) đều hội tụ sạch `TRE = 0.003916 .. 0.003938 mm`, `status="ESTIMATED"`.
   - **Xác minh 2 ca thật trên `PythonSlicer` 3.9.10 (`FIT 4 + HELD-OUT 2` khởi tạo trực tiếp qua `init_ios_mm` / `init_lps_mm`):**
     - `real_lower`: `det=1.000000 scale=1.003110750 max_edge=0.922% spread=0.641995 -> _initial PASS | P2V(init_ios/lps) n=4000 RMS=0.340266 mm TRE=0.489732 mm inlier=0.9905 iters=23`
     - `real_upper`: `det=1.000000 scale=0.999043590 max_edge=2.758% spread=0.732066 -> _initial PASS | P2V(init_ios/lps) n=4000 RMS=0.323995 mm TRE=0.358070 mm inlier=0.9762 iters=27`
2. **`P1-2` (`slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py`) — ĐÃ ĐÓNG HOÀN TOÀN:**
   - **66/66** biến thể AI vòng 1 (gồm đủ 32/32 chuỗi từng lọt: `'localAssistant12'`, `'deskCodex6'`, `'codex6-audit'`, `'codex2_review'`, `'ai—assistant'`, `'ai–agent'`, `'dr‑agent'`, `'team|codex'`, `'dr@openai'`, `'\u200bai'`, `'\ufeffai'`, `'ＡＩ'`, `'ａｇｅｎｔ'`, `'Aİ'`, `'codex²'`, `'ai①'`, ...) nay đều bị chặn `is_ai_actor == True` (0 lọt).
   - **27/30** biến thể red-team bổ sung (`'c\u200do\u2060dex2'`, `'\u202eagent'`, `'ｃｏｄｅｘ２'`, `'AI\u00ad'`, `'deepseek٣@bs'`, `'team/llama٢'`, `'dr.claudette+codex2'`, `'Claudette_Agent'`, `'BácSĩCodex2'`, `'BSAssistant12'`, `'localCodex6Audit'`, `'my_cOdEx2'`, `'Dr_CoDeX6'`, `'teamGpt4'`, `'codex\ufe0f'`, `'ai\u180e'`, `'\u200b\ufeff'`, `'—|+'`, ...) bị chặn.
   - **38/38** tên bác sĩ/người thật (gồm `'Dr. Claudette'`, `'dr.claudette'`, `'DrClaudette'`, `'Dr. Claire'`, `'Dr. Claudia'`, `'Dr. Claudine'`, `'BS. Nguyễn Minh Hải'`, `'BS. Trần Anh Tuấn'`, `'BS. Nguyễn Văn Ái'`, 3 tên tiếng Việt tổ hợp NFD như `'BS. Nguye\u0302\u0303n Va\u0306n A\u0301i'`, `'Dr. Ailinh'`, `'Dr. Ái-Linh'`, `'BS-01'`, `'Dr. A1'`, `'Dr. Mai12'`, `'BAC-SI-TAI-MAY'`, `'SYNTHETIC-REVIEWER-1'`) cho **0/38 chặn nhầm**.
   - Ghi nhận biên có chủ đích: `'Dr. Ai-Linh'` (không dấu, tách từ độc lập `'Ai'`) trả `True` nhất quán với `ivn.decision.model._is_ai('Dr. Ai-Linh') is True`; khi có dấu `'Dr. Ái-Linh'` hoặc viết liền `'Dr. Ailinh'` trả `False`.
3. **`P2-3` (`ivn/real_setup.py`) — ĐÃ ĐÓNG HOÀN TOÀN:**
   - **Symlink trỏ đích chỉ đọc (`0o444`):** cả hai kịch bản commit thành công và rollback lỗi file thứ 2 đều **không** `chmod` đích symlink (`lstat` + `S_ISREG` giữ nguyên đích `0o444` và nội dung gốc, 0 tệp rác). Symlink treo (`dangling`) rollback nguyên trạng không lỗi.
   - **Tệp thường chỉ đọc (`0o440` & `0o444`) mô phỏng NTFS:** `_make_writable` gỡ bit chỉ đọc trên `.bak` trước cả `os.replace` hoàn tác lẫn `Path.unlink` trong `finally`, và `_restore_backup` khôi phục chính xác quyền `0o440` / `0o444` gốc.
   - **Lỗi kép (cả `replace` thứ 2 lẫn `replace` hoàn tác đều lỗi):** giữ nguyên bản sao `.bak` mang quyền `0o444` và đúng byte gốc để phục hồi thủ công.
4. **Đối chiếu nguồn BSR & OSS trong `V2-44_DONE.md`:**
   - Đã kiểm chứng trực tiếp trên đĩa: `R_B_verification.md` mục 12 (`0x141a2cf60`, `0x140b888c0`), `R_D_bspcad_L3.md §3` (`0x140ed9ab0`, `0x140e20a10`), bảng `meta_functions` trong `/Users/dinhphuhuy/Desktop/blue/x/tech/functions.sqlite` xác nhận đủ 4 hàm `BlueSkyPlan.exe_7427C8405226` (`141a2cf60`, `140b888c0`, `140ed9ab0`, `140e20a10`), `BlueSkyPlan4_wizard.xml`, `AREG_IOSCBCT.py` (L203–223, 611–619) và `Dental-CBCT-Viewer/src/core/registration.ts` (L108–167).

## 3. Phát hiện còn lại (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 3 (ghi chú kỹ thuật không chặn merge)**
  1. **P2-1 (ngoài phạm vi V2-44, giữ nguyên từ vòng 1):** `ivn/decision/model.py:_is_ai` (được gọi tại `ivn/options.py:158`) và `ivn/review.py:57` (`ReviewGraph.transition`) chưa đồng bộ quy tắc chuẩn hóa mở rộng của `workflow_gate.is_ai_actor`. Đã ghi nhận rõ trong `V2-44_DONE.md` là nằm ngoài phạm vi V2-44 để tránh mở rộng diff.
  2. **P2-2 ([workflow_gate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244R/slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py#L51-L65)):** 3/30 mẫu red-team siêu hẹp chưa bị chặn gồm ký tự nối grapheme vô hình thuộc nhóm `Mn` (không phải `Cf`) U+034F (`'a\u034fi'`, `'co\u034fdex'`) và ghép thường không phân tách/không CamelCase (`'codex2review'`, chủ đích tránh substring khớp nhầm tên người).
  3. **P2-3 ([reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244R/ivn/reg_p2v.py#L28-L29)):** Ngưỡng lệch từng cạnh `_MAX_SEED_EDGE_DEVIATION = 0.03` (3%) nằm sát mức đo trên `real_upper` (`max_edge=2.758%`; `real_lower=0.922%`). Với ca thật có 2 mốc chấm quá gần nhau bị lệch tay `> 3%`, `_initial` sẽ fail-closed (`Distorted landmark seed`), yêu cầu đặt mốc trải rộng hơn hoặc khởi tạo bằng `init_T_lps_from_ios`.

## 4. Kết quả thực thi nguyên văn (qua `resource_guard.py`)

1. **Pytest bộ mục tiêu (`.venv`, `resource_guard.py --kind python --wait`, `-q -n 1`, `IMPLANTVN_DEMO_BUNDLE_DIR` bật):**
   - `tests/test_v2_44_core_hardening_p2.py tests/test_v2_23_reg_p2v.py tests/test_v2_16_real_setup.py tests/test_reg_auto.py tests/test_reg_crown.py tests/test_reg_extra.py tests/test_reg_init_triplet.py tests/test_reg_init_triplet_bsr.py tests/test_reg_stability.py slicer/ImplantVN/tests/test_workflow_modes.py slicer/ImplantVN/tests/test_slicer_shell.py slicer/ImplantVN/tests/test_reg_step.py slicer/ImplantVN/tests/test_v2_15_clinic_import.py slicer/ImplantVN/tests/test_v2_36_reg_fit_bite_ui.py` *(lưu ý: repo dùng `test_workflow_modes.py`, không có tệp tên `test_workflow_gate.py`)*:
     → **`586 passed, 1 skipped in 151.12s (0:02:31)`** (exit `0`; 1 bài skip là `test_vtk_cbct_surface_preserves_ijk_to_lps_affine` do `.venv` thiếu `vtk`, đã chạy đạt trên `PythonSlicer`).
2. **`PythonSlicer` 3.9.10 (`resource_guard.py --kind python --wait`, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`):**
   - `PYTHON_SLICER_IVN: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V244R/ivn/__init__.py`
   - `PYTHON_SLICER_PY39_IMPORTS_OK`
   - `PYTHON_SLICER_VTK_TEST_PASS`
   - `[real_lower] FIT 4 + HELD-OUT 2: det=1.000000 scale=1.003110750 max_edge=0.922% spread=0.641995 -> _initial PASS | P2V(init_ios/lps) n=4000 RMS=0.340266 mm TRE=0.489732 mm inlier=0.9905 iters=23`
   - `[real_upper] FIT 4 + HELD-OUT 2: det=1.000000 scale=0.999043590 max_edge=2.758% spread=0.732066 -> _initial PASS | P2V(init_ios/lps) n=4000 RMS=0.323995 mm TRE=0.358070 mm inlier=0.9762 iters=27`
   - `PythonSlicer scripts/slicer_reg_fit_bite_check.py` (exit `0`):
     - `real_lower`: `FIT 4/4, HELD-OUT 2/2, TRE (RMS) 0.451601 mm, FIT RMS 0.246102 mm, surface RMS 0.417202 mm, gates ('target_coverage_ratio', 'reference_tooth_count', 'translation_dispersion')`
     - `real_upper`: `FIT 4/4, HELD-OUT 2/2, TRE (RMS) 0.397134 mm, FIT RMS 0.497619 mm, surface RMS 0.400046 mm, gates ('target_coverage_ratio', 'reference_tooth_count', 'icp_run_failed', 'no_successful_run', 'stability_not_converged')`
3. **`Slicer 5.8.1` Qt/MRML (`resource_guard.py --kind slicer --wait`, `--no-splash --no-main-window`):**
   - `scripts/slicer_reg_fit_bite_check.py` (exit `0`, nạp `.../AUDIT-V244R/ivn/__init__.py`):
     - `[V2-36] real_lower PASS FIT, HELD-OUT, blocked bite/SHOT, stale Undo/Open/step, graph` (`TRE (RMS) 0.451601 mm, FIT RMS 0.246102 mm, surface RMS 0.417202 mm`)
     - `[V2-36] real_upper PASS FIT, HELD-OUT, blocked bite/SHOT, stale Undo/Open/step, graph` (`TRE (RMS) 0.397134 mm, FIT RMS 0.497619 mm, surface RMS 0.400046 mm`)
     - `[V2-36] PASS case switch and scene close`
   - `scripts/slicer_reg_drag_check.py` (exit `0`, nạp `.../AUDIT-V244R/ivn/__init__.py`):
     - `[V2-27] real_lower PASS drag, rollback, deferred parent detach, pivot, P2V, graph unchanged. Relative TRE 0.696112 -> 0.049571 mm, P2V RMS 0.345374 mm`
     - `[V2-27] real_upper PASS drag, rollback, deferred parent detach, pivot, P2V, graph unchanged. Relative TRE 0.853818 -> 0.093154 mm, P2V RMS 0.316796 mm`
     - `[V2-27] scene close PASS`
4. **Cổng tĩnh:**
   - `scripts/check_portability.py` → `OK: 0 portability violations found.`
   - `scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"` → `Windows readiness: 255 files, 0 findings (advisory)`
   - `scripts/check_wp_gate.py --repo "$PWD" --wp V2-44 --base 112f7aa` → `OK: WP V2-44 passed anti-shortcut & anti-overfit gate.`
   - `scripts/check_wp_gate.py --repo "$PWD" --wp V2-44 --base main` → `OK: WP V2-44 passed anti-shortcut & anti-overfit gate.`

## 5. Ranh giới đã kiểm vs chưa kiểm

- **Đã kiểm:** phạm vi diff `35991d2..7df4904` & `112f7aa..HEAD`, `git merge-tree --write-tree main HEAD`, AST Python 3.9, thử phá độc lập ngoài pytest cho toàn bộ bản vá `P1-1`, `P1-2`, `P2-2`, `P2-3`, bộ `pytest` 14 tệp (`586 passed, 1 skipped`), `PythonSlicer` 3.9.10 (bù VTK + `init_ios_mm`/`init_lps_mm` P2V + `slicer_reg_fit_bite_check.py` trên `real_lower`/`real_upper`), `Slicer 5.8.1` Qt/MRML (`slicer_reg_fit_bite_check.py` + `slicer_reg_drag_check.py`), 3 cổng tĩnh và đối chiếu nguồn BSR/OSS.
- **Chưa kiểm:** chưa chạy trên máy trạm Windows thật (hành vi NTFS chỉ đọc ở `real_setup.py` được kiểm chứng bằng mô phỏng quyền `0o440`/`0o444` trên macOS), chưa chạy lại toàn bộ 6116 test toàn repo (tác giả ghi trong `V2-44_DONE.md`), chưa nghiệm thu lâm sàng (mốc trên `real_lower`/`real_upper` mang nhãn `ESTIMATED`).
