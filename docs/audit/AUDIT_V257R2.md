VERDICT: PASS

# AUDIT-V257R2 · Wave 7 Surgical Re-Audit · `cf5666a..78660dc` · `team/AUDIT-V257R2`
Kết quả: **0 P0 · 0 P1 · 0 P2** (1 ghi chú dọn mã chết P3 không ảnh hưởng runtime). Đủ điều kiện merge vào `main`.
Phạm vi diff `cf5666a..78660dc`: 3 tệp (`+526/-140`) gồm `ivn/reg_auto.py`, `tests/test_v2_57_reg_auto_and_crown_p0_p1.py`, `outputs/agent_mailbox/to_claude/V2-57_DONE.md` (`ivn/crown.py` 0 dòng thay đổi).
Đã xác nhận `ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V257R2/ivn/__init__.py` trên cả `.venv` (Python 3.14.6 / NumPy 2.5.5) và `PythonSlicer` (Python 3.9.10 / NumPy 1.26.4 / VTK 9.2.20230607). Mọi lệnh chạy qua `resource_guard.py --kind python --wait --` (1 luồng, VTK Sequential).

## 1. Tái hiện nguyên văn 4 phản ví dụ `AUDIT_V257R.md` (dòng 23–71, khớp hệt trên `.venv` & `PythonSlicer`)
- **P0 · R-1 (14 ellipsoid `[3.3, 3.3, 13]` mm, `p[:,:2] *= 1.15`, `J = [0, 4, 9, 13]`, diện tích thật `4/14 = 0.285714`):**
  - `(240, False)` -> `UNKNOWN`, `transform=None`, `target/spatial/area/effective = 0.285714 / 0.282432 / 0.285799 / 0.285714`.
  - `(48, False)` -> `UNKNOWN`, `transform=None`, `0.666667 / 0.361406 / 0.319646 / 0.666667` (`spatial` & `area < 0.50`).
  - `(48, True)` (đặt `nn[960:] = 0`) -> `UNKNOWN`, `transform=None`, `0.666667 / 0.361406 / 0.319646 / 0.666667`.
- **P0 · R-2 (`UserList(A)`, `deque(A)`, `list(map(deque, A))` với `A[0][3] = A[1][1] = True` và `np.bool_(True)`):**
  - Cả `reg_auto._aff` và `reg_auto.teeth_surface_from_mask` đều ném `AutoRegError` **12/12 lượt (100%)**.
- **P1 · R-4 (Scanbody `C_3` với `σZ = σX`, chia 48 mặt phía `+X` thành 3 tam giác tại trọng tâm, `c_vert` lệch trục `0.631252 mm`):**
  - Cả `Q = I` và `Q = R` đều trả `UNKNOWN`, `transform=None`, `reasons=('mo_ho: scanbody 3-fold symmetry (120 deg)',)` (tư thế quay `120°` quanh trục thật có `target_coverage = 0.934483`, `energy_ratio = 0.925711 >= 0.90`).
- **P2 · R-5 (`_grid_sample(x, 500, rng=257)` trên 50 vòng xoắn ốc `P`, đối xứng `D_40`, `|Aut| = 80`):**
  - Giao với ảnh `SE(3)` (`R, t=(600, -500, 624.5)` mm), `×7`, và ánh xạ ngược hoán vị `seed=258` đạt **`[480, 480, 480]`** (`100%` bất biến tập hợp; `480 = 6 × 80` là bội bất biến cực đại `<= 500`).
  - Đám mây phi đối xứng (`ellipsoid [4,2,1]`, gần suy biến `U·diag(10, 10+1e-13, 3)`, xoắn côn `C_1`) đều giữ đúng **`[500, 500, 500]`**.

## 2. Probe đối kháng mở rộng (kiểm tra rò biên mới & kiểm tra không chặn oan)
- **R-1 quét độ thưa cực hạn (`4/14` răng):** Giảm số điểm 10 răng ngoài IOS `240 -> 96, 48, 36, 24, 20, 16, 12, 10, 8` (`zero in {False, True}`, chênh mật độ tới `30:1`) và `960-vs-(240..16)` trên `[3.3,3.3,13]` & `[4.5,4.5,14]` đều bị chặn `UNKNOWN` (`area_cov = 0.278..0.479 < 0.50`). Chỉ khi giảm xuống `6` điểm/răng (khoảng cách láng giềng thứ 6 vượt trần chống nhiễu ngoại lai `d_cap = 8R = 8 mm`) trọng số `d_6^2` mới bão hòa theo đúng thiết kế chống điểm nhiễu cô lập.
- **R-1 kiểm không chặn oan cung `>= 50%` diện tích:** Trên `[3.3,3.3,13]`, các cung `8/14 (57.1%, rải & hai bên)`, `9/14 (64.3%)`, `10/14 (71.4%, liên tiếp 2..11 & 1..10)`, `12/14 (85.7%)`, `14/14 (100%)` — kể cả mật độ lệch `(240/48)` — đều trả **`ESTIMATED`**. Trên dữ liệu thật cắt về dải vành thân răng mà IOS phủ `>=50%`, cả `real_lower` (`n=27,773`, `pt/sp/ar/ef = 0.6705 / 0.6586 / 0.6708 / 0.6310`) và `real_upper` (`n=21,077`, `0.7076 / 0.6860 / 0.7025 / 0.7076`) đều trả **`ESTIMATED`**.
- **R-2 ma trận container/kiểu lạ:** `112/112` phép thử (`False`/`np.bool_(False)` tại `[0,1]`, `True`/`np.bool_(True)` tại `[3,3]`, `0-d bool ndarray`, `complex`, `str`, `None` × `list`, `UserList`, `deque`, `list[deque]`, generator lồng nhau, `ndarray(object)` `(4,4)` & `(4,)`) đều ném `AutoRegError` ở cả `_aff` và `teeth_surface_from_mask`; `_pts_nrm` chặn `False` trong `UserList`/nested `deque`; `UserList`/`deque`/generator số thực hợp lệ khớp `np.eye(4)`.
- **R-4 đa diện & tứ diện thuận tay `T`:** `D_2..D_6` có `mat_surf` liên tục đẳng hướng + `dip_surf = 0` + chia 48 mặt `+X` + đích lệch `SE(3)` đều `UNKNOWN`. Đặc biệt, scanbody đối xứng tứ diện thuận tay `T` (`|Aut|=12` trong `SO(3)`, không mặt phẳng gương, mọi tích phân bề mặt bậc 1–3 suy biến/đẳng hướng, chia lệch 48 mặt theo hướng `(0.83, 0.41, -0.27)`) tại `Q in (I, R)` đều bị chặn `UNKNOWN` (`half-turn` / `3-fold symmetry`). Scanbody trụ vát bất đối xứng thật trả `ESTIMATED` (`max_err = 2.34e-13 mm`).
- **R-5 sóng hài bậc cao & đẳng hướng 3D:** Đám mây sóng hài `(11, 13)` (`|Aut|=1`), `U·diag(10, 10+1e-13, 10-1e-13)` suy biến 3 chiều, và xoắn thuôn `C_25` (`80×25`, `|Aut|=25`) đều đạt `len=500`, giao **`[500, 500, 500]`**.
- **Ghi chú P3 (cosmetic):** `ivn/reg_auto.py:373–385` còn đoạn đầu hàm `_orient_axis_invariant` dư (không có `return` cuối) nhưng bị định nghĩa đè ngay bởi bản hoàn chỉnh ở dòng `414`, không ảnh hưởng thực thi.

## 3. REAL_CASES, Pytest đích, Cổng kỹ thuật & Nguồn đối chiếu
- **REAL_CASES (`PythonSlicer` headless, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, kiểm kỹ thuật tại chỗ — chưa nghiệm thu lâm sàng):**
  - `real_lower`: `66,776` điểm, `UNKNOWN`, `transform=None`, `pt/sp/ar/ef = 0.297637 / 0.311708 / 0.296414 / 0.285152`, `RMS = 0.370315 mm`; bất biến `SE(3)` (`||t||=1000 mm`) giữ `66,776 -> 66,776` điểm (`max_err = 1.622e-13 mm`).
  - `real_upper`: `44,731` điểm, `UNKNOWN`, `transform=None`, `pt/sp/ar/ef = 0.350272 / 0.365854 / 0.351268 / 0.347474`, `RMS = 0.363537 mm`; bất biến `SE(3)` (`||t||=1000 mm`) giữ `44,731 -> 44,731` điểm (`max_err = 1.621e-13 mm`).
- **Pytest đích:** `tests/test_v2_57_reg_auto_and_crown_p0_p1.py`, `tests/test_reg_auto.py`, `tests/test_v2_06_reg_bite_hardening.py`, `tests/test_audit_v206.py`, `tests/test_v2_23_reg_p2v.py`, `slicer/ImplantVN/tests/test_reg_step.py` -> **`200 passed, 1 skipped` trong `52.88 s`**. Test VTK `test_reg_step.py:181` chạy trực tiếp trong `PythonSlicer` PASS (`max_err = 0.175904 <= 0.4 mm`).
- **Cổng kỹ thuật:** `AST_39_OK` (cả 3 tệp Python); `check_portability.py` (`0` vi phạm); `check_windows_readiness.py` (`257` tệp, `0` phát hiện); `check_wp_gate.py --repo "$PWD" --wp V2-57 --base main` (`OK`); `git merge-tree --write-tree main HEAD` sạch (`main=cc41298`, `HEAD=78660dc`, tree `b604695f85b797cf7ded9fe74fca44b6c1ba4508`).
- **Đối chiếu BSR & OSS:** Đọc trực tiếp `/Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_B_registration_safety_L3.md` (`BSP!0x140b88580`, `0x140939380`, `0x140bad360`) và `/Users/dinhphuhuy/Desktop/implant/opensource/{SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py, Dental-CBCT-Viewer/src/core/registration.ts}`: các chỉ số inlier/RMS tự chọn của ICP không bảo chứng độ phủ toàn cung nên cổng diện tích `d_6^2` + ô đa tỷ lệ `2R/4R/6R` tại `reg_auto.py` là lớp chặn fail-closed cần thiết.
