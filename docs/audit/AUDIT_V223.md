VERDICT: PASS — P0: 0 · P1: 0 · P2: 3

# AUDIT-V223: kiểm chéo độc lập `team/V2-23` (`c702ca0`)

Ngày 14/12/2026. Thanh tra độc lập (Antigravity / Gemini) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223` (nhánh `team/AUDIT-V223`, tạo từ `team/V2-23` `c702ca01e22c977d540f61455544b9c56cf00ee2`), không sửa mã sản phẩm, không để lại tệp untracked trong git. Mức kiểm chứng: kỹ thuật trên macOS (`.venv` + `PythonSlicer` 3.9.10 trên `real_lower` và `real_upper` cùng bộ probe giải tích/phản ví dụ độc lập); **chưa** chạy trên máy trạm Windows thật, **chưa** chạy full repo suite, **chưa** nghiệm thu lâm sàng.

## 1. Phạm vi diff, đường dẫn `ivn` và thiết kế toán học

- **Git baseline & diff:** `git merge-base main HEAD = 654e029881c33c2904a639529583acece430462d`. `git diff --stat main...HEAD` gồm đúng 4 tệp (`+732` dòng):
  - [reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/ivn/reg_p2v.py) (+358)
  - [bench_v2_23_reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/scripts/bench_v2_23_reg_p2v.py) (+120)
  - [test_v2_23_reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/tests/test_v2_23_reg_p2v.py) (+232)
  - [V2-23_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/outputs/agent_mailbox/to_claude/V2-23_DONE.md) (+22)
- **Đường dẫn import `ivn`:**
  - `.venv`: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/ivn/__init__.py`
  - `PythonSlicer 3.9.10`: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/ivn/__init__.py`
- **Kiểm tra công thức `SE(3)` Gauss–Newton trong [reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/ivn/reg_p2v.py):**
  - Trường khoảng cách có dấu `_DistanceField` (L143–L190) dựng từ giao cạnh subvoxel mức `iso`, nội suy tam tuyến tính cùng đạo hàm giải tích nhất quán theo không gian vật lý LPS (`∂F/∂x = (∂F/∂u) @ linear⁻¹`) và bão hòa ngoài FOV về `cutoff` với gradient `0` (giữ điểm ngoài FOV ở mẫu số của `inlier_fraction`).
  - Tuyến tính hóa tiếp tuyến `SE(3)` quanh `center` có trọng số Huber IRLS (`J = [(p - center) × g, g]`, `weights = delta / max(delta, |r|)`) khớp dấu với bước cập nhật Rodrigues `Rotation.from_rotvec(step[:3])` và `update[:3, 3] = center - rot @ center + step[3:]`; mọi bước cập nhật đi qua `frames.assert_rigid` (`det = +1`) và tìm kiếm đường thẳng đơn điệu trên mất mát Huber cắt cụt `_loss`.
  - Fail-closed toàn diện (`RegistrationError`) cho `NaN`/`Inf`, `bool`, mảng thiếu hạng/suy biến 3D, affine lệch chuẩn/phản chiếu/shear, thiếu chồng lấp, và hạng 6 trên cả hệ Gauss–Newton lẫn gradient CBCT gốc (`check_observability`). Nhãn đầu ra khóa cứng `status="ESTIMATED"`, `frame="CBCT_LPS"`, `requires_doctor_confirmation=True`.

## 2. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 3 (ghi nhận kỹ thuật đúng phạm vi, không chặn merge)**
  1. **P2-1 — Mặt cầu trên thể tích nhị phân `0/1` qua `check_observability` ([reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/ivn/reg_p2v.py#L192-L214)):** Trên trường vô hướng liên tục (kể cả mặt cầu lệch lưới bán voxel, ellipsoid tròn xoay `a=b≠c`, và hình trụ), `check_observability` chặn đúng suy biến quay bằng `RegistrationError`. Tuy nhiên, trên mặt cầu **nhị phân** `uint8` (`0/1`, `iso=0.5`), sai phân trung tâm không làm trơn qua `map_coordinates(..., order=1)` phản ánh bậc thang voxel thay vì pháp tuyến hướng tâm; với nhiễu ban đầu `12°` + `(2, -1, 1.5) mm`, hàm chấp nhận kết quả (`rms_mm=0.1744`, `min_eig=85.45`) với sai số quay `18.18°` và `heldout_tre_mm=2.2323 mm`. Mô-đun được thiết kế cho CBCT vô hướng liên tục (`int16`/`float`) và luôn gắn `ESTIMATED`.
  2. **P2-2 — Không kiểm tỷ lệ ở `_initial` và không khử trùng tọa độ IOS ([reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/ivn/reg_p2v.py#L86-L97), [L320-L322](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/ivn/reg_p2v.py#L320-L322)):** `_initial` kiểm `det > 0`, `spread >= min_spread` và `rank >= 2` mà không chặn lệch tỷ lệ `scale != 1` tại mốc khởi tạo (trong probe `1.5x` bị chặn ở `_system` bằng `Insufficient point-to-volume overlap`). Ngoài ra `points_ios_mm` chỉ kiểm `len >= 6` mà không khử trùng lặp: `6` điểm duy nhất lặp `20` lần vượt qua kiểm tra `spread` và giải hệ 6 phương trình cho `rms=6e-6 mm` dù ở cực tiểu sai (`tre=8.7969 mm`); `3` điểm lặp `10` lần vẫn bị chặn bởi `_spread`.
  3. **P2-3 — Phạm vi đề xuất chưa nối cổng lâm sàng và benchmark theo pose tham chiếu ([reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/ivn/reg_p2v.py#L7), [bench_v2_23_reg_p2v.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/scripts/bench_v2_23_reg_p2v.py#L3-L5)):** Như tài liệu đã nêu, `reg_p2v` mới là bước tinh chỉnh cục bộ chưa nối `ivn/reg.py` (cổng G1–G3) hay UI Slicer, và `bench_v2_23_reg_p2v.py --real` đo phục hồi so với `propose_auto_registration` (`ESTIMATED`) thay vì mốc lâm sàng độc lập.

## 3. Kết quả probe giải tích & phản ví dụ độc lập (chạy ngoài repo trên cả `.venv` và `PythonSlicer 3.9.10`)

- **Bất biến `SE(3)` & `det(R) = +1`:** Biến đổi 5 hệ quy chiếu thế giới `SE(3)` ngẫu nhiên (`±5000 mm`), biến đổi khung `IOS` nội tại `SE(3)`, và affine nghịch dấu thuận tay phải (`diag(-0.5, -0.5, 0.5, 1)`): sai khác cực đại `< 1e-7` mm ở `T_lps_from_ios` và sai số tương đối ma trận thông tin `< 1e-7`; `|det(R) - 1| < 1e-12`.
- **Bất biến hoán vị, ma trận thông tin & đảo pháp tuyến:** Qua 5 hoán vị ngẫu nhiên của `points_ios_mm`, `normals_ios`, `heldout_*`, `init_*` và phóng đại chuẩn pháp tuyến `7.5x`, cả `T_lps_from_ios`, `information_matrix`, `center_lps_mm`, `rms_mm`, `inlier_fraction`, `iterations`, và `normal_agreement_fraction` trùng khít (`assert_array_equal`); `information_matrix` đối xứng xác định dương và khớp `JᵀWJ` tính độc lập (`rtol=1e-12, atol=1e-12`). Đảo dấu toàn bộ pháp tuyến giữ nguyên kết quả (`normal_agreement_fraction > 0.95`); đảo 50% pháp tuyến làm `normal_agreement_fraction < 0.60`.
- **Hội tụ dưới `15%` ngoại lai & nhiễu `±8°` / `±3 mm`:** 10 seed ellipsoid liên tục (`max_tre_cont = 0.006703 mm`), 10 seed nhị phân (`max_tre_bin = 0.051664 mm`), và 15% ngoại lai tụ đám trên phantom cung hàm hình chữ U (`tre = 0.002844 mm`, `rms = 0.011609 mm`, `fitness = 0.8500`, `13` vòng).
- **Suy biến hạng 6, biên FOV & đầu vào lỗi:** Mặt cầu liên tục đúng lưới, mặt cầu liên tục lệch lưới `(0.37, -0.41, 0.23)` voxel, ellipsoid tròn xoay `(10, 10, 5)`, và hình trụ đều raise `RegistrationError`; biên `ijk = 0` và `ijk = shape - 1` giữ `fitness ∈ [0, 1]` (`0.9804`); `NaN` ở lát CBCT ngoài ROI raise `RegistrationError`; CBCT `float16` chạy đúng (`tre = 0.001944 mm`).

## 4. Kết quả thực thi bắt buộc (nguyên văn)

- **Pytest (`.venv`, `-q -n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`):**
  - `PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1 tests/test_v2_23_reg_p2v.py` → **`66 passed in 1.59s`**
  - `PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1 tests/test_v2_23_reg_p2v.py tests/test_v2_06_*.py tests/test_audit_v206*.py tests/test_reg*.py` → **`215 passed in 74.93s (0:01:14)`**
  - `PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1 tests/contracts/test_wp07_reg.py tests/contracts/test_wp07b_reg_robustness.py tests/hardening/test_reg_bite_hardening.py` → **`215 passed in 194.62s (0:03:14)`**
- **`PythonSlicer 3.9.10` (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):**
  - `scripts/bench_v2_23_reg_p2v.py --real` (exit `0`, `1m31s`), in `3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V223/ivn/__init__.py`:
    - `real_lower`: `status="ESTIMATED"`, `n_fit=4000`, `n_eval=1000`, `iso_value=1664.0`, `initial_tre_mm=5.920342115455957`, `rms_mm=0.3316419318100078`, `recovery_tre_mm=0.053127316012125086`, `fitness=0.9895`, `iterations=27`, `prep_s=53.588226708`, `fit_s=2.7215356669999977`
    - `real_upper`: `status="ESTIMATED"`, `n_fit=4000`, `n_eval=1000`, `iso_value=1279.0`, `initial_tre_mm=5.979911713198468`, `rms_mm=0.31134055024331303`, `recovery_tre_mm=0.07470968086796549`, `fitness=0.97625`, `iterations=30`, `prep_s=31.996854374999998`, `fit_s=1.902156000000005`
- **Portability, Windows Readiness & WP Gate:**
  - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py` → `OK: 0 portability violations found.`
  - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --wp V2-23 --base main` → `OK: WP V2-23 passed anti-shortcut & anti-overfit gate.`
  - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py` → `Windows readiness: 219 files, 1 findings (advisory)` (`scripts/check_wp_gate.py:92`).
