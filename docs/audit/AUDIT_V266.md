VERDICT: PASS — P0: 0 · P1: 0 · P2: 3 (không chặn merge; đủ điều kiện ghép `team/V2-66` lên `main`)

# AUDIT-V266: Kiểm định đối kháng độc lập khác hãng `team/V2-66` (`7be9ce7`, gốc `53d0e90`, đối chiếu `main` `0f0baf7`)

- **Ngày kiểm định:** `2026-12-16`
- **Thanh tra viên độc lập:** Antigravity (`Gemini 4 Carbon High`) — kiểm chéo khác dòng/khác hãng với nhóm thực thi `V2-66` (`Claude Sonnet 5.5` + `Gemini Neon Extra`).
- **Worktree & nhánh:** `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V266` (`team/AUDIT-V266` tách từ `team/V2-66` tại `7be9ce7`). Không sửa bất kỳ tệp mã sản phẩm, cấu hình, script hay test nào (`ivn/`, `slicer/`, `scripts/`, `config/`, `tests/`); không mở Slicer GUI; không merge/push; chỉ ghi và commit duy nhất tệp báo cáo này (`docs/audit/AUDIT_V266.md`).
- **Mức kiểm chứng (tuân `AGENTS.md` §4):**
  1. **Synthetic + phản ví dụ giải tích đa pose `SE(3)` độc lập** (chạy trực tiếp bằng `.venv` Python `3.14.6`, NumPy `2.5.5` qua `resource_guard.py --kind python --wait`).
  2. **Thực nghiệm trên 2 ca mẫu BlueSky tại chỗ (`real_lower`, `real_upper`) trong `PythonSlicer` thật** (`Python 3.9.10`, NumPy `1.26.4`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, qua `resource_guard.py --kind python --wait`, không mở Slicer GUI, không in/lưu PHI; mọi mốc/pose kiểm thử mang nhãn `RESEARCH ONLY / ESTIMATED`).
  3. **Chưa kiểm chứng:** máy trạm Windows thật tại phòng khám, hiệu chuẩn thiết bị dẫn đường đích (`XNav`/`Navident`), và nghiệm thu lâm sàng bởi bác sĩ.

---

## 1. Kiểm tra phạm vi diff, cô lập nhánh Wave 8 và đường dẫn nạp `ivn`

- **Xác minh `ivn.__file__`:**
  - `.venv` (`Python 3.14.6`): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V266/ivn/__init__.py`
  - `PythonSlicer` (`Python 3.9.10`): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V266/ivn/__init__.py`
- **`git diff --name-status 53d0e90..HEAD` (đúng 10 tệp, `+601 / -70` dòng, `git diff --check 53d0e90..HEAD` sạch):**
  1. `M` `ivn/decision/model.py` (`+44 / -33`)
  2. `M` `ivn/guide_pipeline.py` (`+16 / -1`)
  3. `M` `ivn/guide_window.py` (`+22 / -2`)
  4. `M` `ivn/nav_export.py` (`+53 / -10`)
  5. `M` `ivn/reg_p2v.py` (`+22 / -5`)
  6. `M` `ivn/xnav_case_export.py` (`+44 / -13`)
  7. `A` `outputs/agent_mailbox/to_claude/V2-66_DONE.md` (`+14`)
  8. `M` `slicer/ImplantVN/ImplantVNLib/logic/pano_step.py` (`+13 / -2`)
  9. `M` `tests/test_v2_48_nav_export_frames.py` (`+1 / -1`)
  10. `A` `tests/test_v2_66_reg_p2v_p1_and_core_p2.py` (`+375`)
- **Xác nhận cô lập phạm vi & luật cứng:**
  - **0 chạm** `tests/contracts/` và các mô-đun thuộc sở hữu riêng của Technical Lead (`ivn/frames.py`, `ivn/geom/`, `ivn/review.py`, `ivn/report_guard.py`).
  - **0 giao cắt tệp** với toàn bộ các nhánh Wave 8 song song: `team/V2-61` (`ae9984d`), `team/V2-62` (`98fe795`), `team/V2-63` (`b314bc7`, đã lên `main` tại `0f0baf7`), `team/V2-64` (`bcf52f4`), `team/V2-65` (`e326840`), `team/V2-67` (`0f0baf7`).
  - Lưu ý `git diff main..HEAD` chỉ khác `53d0e90..HEAD` đúng phần `V2-63` vừa merge vào `main` (`0f0baf7`) sau khi `V2-66` tách nhánh; **`git merge-tree --write-tree main HEAD`** trả về tree sạch `f4652ad994e3914dc239308926a233c7c1509240` (**exit `0`, 0 xung đột merge**).
  - Không có phép nhân `* -1` đổi tọa độ LPS↔RAS ngoài `ivn.frames`; mọi phép biến đổi cứng trong `reg_p2v.py`, `nav_export.py`, `guide_window.py` đều đi qua `frames.assert_rigid` / `validate_se3`.

---

## 2. Kết quả probe đối kháng độc lập theo từng phân hệ

### 2.1 `ivn/reg_p2v.py` (`P1-1` `check_observability`: Gaussian `sigma=3.0` voxel + chuẩn hóa tay đòn RMS `lever` + `_OBS_MIN_SV_RATIO=0.08`)

- **Kiểm tra False Negative (thử phá bằng hình suy biến rời rạc hóa — `79/79` mẫu bị chặn `100%`, `0` lọt):**
  - **Mặt cầu đẳng hướng (`34/34` bị chặn):** quét `spacing ∈ {0.3, 0.5, 1.0} mm` × `R ∈ {6, 10, 16, 25} mm` × 4 chế độ (`blur1` `σ=1`, `sharp0` nhị phân bậc thang `σ=0` không làm mờ trước, `noisy_hu45` nhiễu CBCT `N(0, 45 HU)`, và `dome_cap` chỏm cầu bán phần `z ≥ 0.15R`). Tỷ số `obs_ratio = σ_6 / σ_1` tại cả pose thật lẫn sau lặp tối ưu nằm trong **`0.00486 .. 0.01071`** (thấp hơn ngưỡng `0.08` ít nhất **`7.47×`**).
  - **Mặt cầu trên lưới CBCT dị hướng (`9/9` bị chặn):** thử tấn công giả thuyết hạt nhân Gaussian đẳng hướng theo chỉ số voxel làm biến dạng mặt cầu thành ellipsoid dẹt trên lưới dị hướng `(0.3, 0.3, 1.0)`, `(0.25, 0.25, 1.2)`, `(0.4, 0.4, 1.0) mm` với `R ∈ {6, 10, 18} mm`. Giá trị lớn nhất đạt `obs_ratio = 0.01830` (ở `(0.4, 0.4, 1.0) mm, R=10 mm`), vẫn thấp hơn `0.08` tới **`4.37×`** → `100%` raise `RegistrationError("Unobservable CBCT intensity gradients")`.
  - **Hình trụ suy biến (`30/30` bị chặn):** quét `spacing ∈ {0.3, 0.5, 1.0} mm` × `R ∈ {6, 10} mm` × 6 cấu hình không nắp/ngắn/xiên:
    - Trụ hở vô hạn thẳng trục (`open_inf_straight`): `obs_ratio = 0.00000` (bị chặn ngay ở `_system` `rank < 6`).
    - Trụ hở vô hạn xoay xiên `SE(3)` `Euler(37°, -28°, 51°)` (`open_inf_oblique`): `obs_ratio = 0.00248 .. 0.00463` → bị chặn `100%`.
    - Quét thành bên hở `|z| ≤ 4.5 mm` trên khối trụ CBCT đặc ngắn `|z| < 6.0 mm` & sát mép nắp `|z| < 5.0 mm`: `obs_ratio = 0.00295 .. 0.00596` → bị chặn `100%`.
    - Ống trụ rỗng thành dày `2.5 mm` (`hollow_tube_wall2p5`, `|z| < 8 mm`): `obs_ratio` tối đa `0.02430` (ở `sp=1.0 mm, R=10 mm`), vẫn thấp hơn `0.08` **`3.29×`** → bị chặn `100%`.
    - Cung trụ hở bán phần `150°` (`[-75°, +75°]`, mô phỏng quét mặt ngoài) xoay xiên: `obs_ratio = 0.00091 .. 0.00480` → bị chặn `100%`.
  - **Mặt phẳng lớn xoay xiên `Euler(23°, -19°, 41°)` (`6/6` bị chặn):** đám mây IOS phẳng bị chặn ở `_spread`, còn dải IOS 3D dày `±0.75 mm` vượt qua `_spread` có `obs_ratio = 0.00019 .. 0.00069 << 0.08` → bị chặn `100%`.
- **Kiểm tra False Positive (cung răng thật, lát cắt bán phần, vùng mất răng nhỏ & CBCT gộp thô — `0` chặn nhầm):**
  - Đoạn 3 răng tổng hợp hẹp (~26 mm): PASS ở cả `sp = 0.3 mm` (`obs_ratio = 0.1680`), `0.5 mm` (`0.1500`), và `1.0 mm` (`0.0902 > 0.08`; xem ghi chú **P2-2**).
  - **Thực nghiệm `PythonSlicer` 3.9.10 trên `real_lower` (`0.20 mm`) và `real_upper` (`0.35 mm`):**

| Phân mảnh / cấu hình trên ca thật (`PythonSlicer` 3.9.10) | `real_lower` `obs_ratio` (biên / `0.08`) | `real_lower` kết quả | `real_upper` `obs_ratio` (biên / `0.08`) | `real_upper` kết quả |
|---|---|---|---|---|
| Toàn cung (`full`, `n_fit=4000`, `n_eval=1000`, lệch đầu `8° + [3,-3,3] mm`) | **`0.4817`** (`6.02×`) | PASS (`TRE 5.9019 → 0.0526 mm`, `RMS 0.3365 mm`, `fitness 0.9858`, `29` vòng) | **`0.4785`** (`5.98×`) | PASS (`TRE 5.9889 → 0.1101 mm`, `RMS 0.3212 mm`, `fitness 0.9758`, `35` vòng) |
| Nửa trước (`p50`, `n=2000`) | **`0.2702`** (`3.38×`) | PASS (`RMS 0.3036 mm`) | **`0.2626`** (`3.28×`) | PASS (`RMS 0.2633 mm`) |
| Mất răng sau 1 bên (`kennedy2`, `n=3144 / 2752`) | **`0.3177`** (`3.97×`) | PASS (`RMS 0.3331 mm`) | **`0.3096`** (`3.87×`) | PASS (`RMS 0.3031 mm`) |
| 1/4 trước (`p25`, `n=1000`) | **`0.2262`** (`2.83×`) | PASS (`RMS 0.2174 mm`) | **`0.2266`** (`2.83×`) | PASS (`RMS 0.2183 mm`) |
| Bán hàm phải (`quad_right`, `n=1873 / 2122`) | **`0.1751`** (`2.19×`) | PASS (`RMS 0.2612 mm`) | **`0.1902`** (`2.38×`) | PASS (`RMS 0.3101 mm`) |
| Bán hàm trái (`quad_left`, `n=1976 / 1719`) | **`0.1936`** (`2.42×`) | PASS (`RMS 0.3386 mm`) | **`0.1811`** (`2.26×`) | PASS (`RMS 0.3110 mm`) |
| ROI hẹp quanh 1 vị trí mất răng `r ≤ 14 mm` (`n=842 / 661`) | **`0.2211`** (`2.76×`) | PASS (`RMS 0.2624 mm`) | **`0.2479`** (`3.10×`) | PASS (`RMS 0.3195 mm`) |
| ROI quanh vị trí mất răng `r ≤ 18 mm` (`n=1183 / 989`) | **`0.1729`** (`2.16×`) | PASS (`RMS 0.2612 mm`) | **`0.2120`** (`2.65×`) | PASS (`RMS 0.3327 mm`) |
| CBCT gộp thô `2×` (`0.40 mm` lower / `0.70 mm` upper) | **`0.5101`** (`6.38×`) | PASS (`TRE 0.0839 mm`) | **`0.4730`** (`5.91×`) | PASS (`TRE 0.1219 mm`) |

- **Bất biến `SE(3)` của `obs_ratio`:** `J' = J · diag(Rᵀ, Rᵀ)` bảo toàn phổ giá trị kỳ dị tới độ chính xác dấu chấm động:
  - 20 phép dời cứng `SE(3)` ngẫu nhiên (`‖t‖ ≤ 1000 mm`) trên mẫu tổng hợp: `max |Δ obs_ratio| = 1.055e-15`.
  - Trên CBCT thật (`Euler(43°, -61°, 118°) + [450, -620, 310] mm`): `real_lower` `|Δ obs_ratio| = 3.830e-15`; `real_upper` `|Δ obs_ratio| = 1.443e-15`.

### 2.2 `ivn/guide_pipeline.py` (Opus55 `#64` `occlusal_axis` với `pair_rel_sep > 0.15` & `reference_up_lps=(0, 0, ±1)`)

- **Quét biên giải tích chính xác `pair_rel_sep` quanh `0.15`:** dựng đám mây trực giao đối xứng `N = 1200` có ma trận hiệp phương sai mẫu chính xác `diag(w_2, w_1, w_0)` ở cả hai cặp suy biến `(w_0 ≈ w_1 << w_2)` và `(w_0 << w_1 ≈ w_2)` với `reference_up_lps = (0, 0, ±1)`:
  - `pair_rel_sep ∈ {0.0500, 0.1000, 0.1400, 0.1499, 0.1500}` → **100% REJECTED (`GuidePipelineError`)**.
  - `pair_rel_sep ∈ {0.1501, 0.1600, 0.1800, 0.2500}` → **100% ACCEPTED**.
  - Khối chữ U cao bất thường (`H ∈ {34, 36, 38, 40} mm`, nghiêng `0°/10°/20°`): không lọt nhầm vào `_is_hollow_dental_arch` (`hollow=False`) và luôn chịu sự kiểm soát của `pair_rel_sep`.
- **Thực nghiệm 12/12 lát cắt trên `real_lower` & `real_upper` (`PythonSlicer` 3.9.10):**

| Lát cắt | `real_lower` `pair_rel_sep` | `real_lower` `no_ref` / `with_ref` (drift) | `real_upper` `pair_rel_sep` | `real_upper` `no_ref` / `with_ref` (drift) |
|---|---|---|---|---|
| `full` | `0.7865` | `C/W/W` · `C/W/W` (`6.01°`) | `0.8174` | `C/W/W` · `C/W/W` (`8.65°`) |
| `p50` | `0.5058` | `C/W/W` · `C/W/W` (`17.15°`) | `0.3022` | `C/W/W` · `C/W/W` (`1.72°`) |
| `kennedy2` | `0.3740` | `C/W/W` · `C/W/W` (`5.81°`) | `0.6199` | `C/W/W` · `C/W/W` (`4.86°`) |
| `p25` | `0.6591` | `C/W/W` · `C/W/W` (`21.59°`) | `0.7100` | `C/W/W` · `C/W/W` (`13.56°`) |
| `quad_right` | `0.6315` | `C/W/W` · `C/W/W` (`8.89°`) | `0.5367` | `C/W/W` · `C/W/W` (`10.26°`) |
| `quad_left` | `0.7093` | `C/W/W` · `C/W/W` (`2.87°`) | `0.5127` | `C/W/W` · `C/W/W` (`13.24°`) |

- **Kiểm tra cung lật / đảo chiều khi truyền `reference_up_lps=(0, 0, ±1)`:**
  - Trên lưới IOS hở thật của cả `real_lower` và `real_upper`, kể cả khi truyền `reference_up_lps=(0, 0, ±1)`: đảo chiều quấn `F[:, ::-1]` → `UNKNOWN`; lật úp `Rx(180°)` → `UNKNOWN`; lật ngang `Rx(90°)` → `UNKNOWN`; trụ ngược `inv` → `WARNING`; trụ xiên ngang `bad` → `WARNING`.
  - Trên cả 12/12 lát cắt đám mây điểm lật `Rx(90°)` kèm trụ đi theo hàm (`roll90_anat`), `check_jaw_orientation(..., reference_up_lps=ref_pole, strict_per_implant=True)` trả về `UNKNOWN` hoặc `WARNING` (`0/12` `CONSISTENT`). Riêng điểm rơi từ `n_curved` xuống PCA khi gọi `occlusal_axis` thuần đám mây điểm trên lát cắt cong bán phần lật `90°` được ghi nhận ở **P2-1**.

### 2.3 `ivn/decision/model.py` (`AUDIT-V244R P2-1` AI actor detector `_is_ai`)

- **Chặn `45/45` danh tính AI đối kháng (`0` lọt):** gồm `"CoDeX"`, `"CLaUdE"`, `"GeMiNi"`, `"aI"`, `"BácSĩCodex2"`, `"codex7b"`, `"GPT-6.3"`, `"Opus 5.5"`, `"Sonnet 5.5"`, `"Haiku-4.5"`, `"NeonExtra"`, `"Carbon4"`, `"Hydrogen2"`, `"Antigravity_CLI"`, `"c\u200bo\u200cd\u200de\ufeffx"` (ZWSP/ZWNJ/ZWJ/BOM), `"a\u00adi"` (SHY), `"\u202eagent"` (RLO), `"ＣｏＤｅＸ"` / `"ＧＰＴ６"` (NFKC fullwidth), `"A\u0130"` / `"GEM\u0130N\u0130"` (`İ` Thổ Nhĩ Kỳ), `"dr.claudette+codex2"`, `"BS_Hải_GPT4o"`, `"subAgent99x"`, `"automated"`, `"\u2800"` (Braille blank), rỗng/khoảng trắng/dấu câu, `None`, `bool`, `int`, `list`, `dict`.
- **Không chặn nhầm `24/24` tên bác sĩ thật (`0` false positive):** gồm `"Dr. Claudette"`, `"dr.claudette"`, `"DrClaudette"`, `"Dr. Craig"`, `"BS. Hải"`, `"BS. Mai"`, `"Dr. Elaine"`, `"BS. Nguyễn Văn Ái"` (cả dựng sẵn NFC lẫn tổ hợp NFD), `"Dr. Claire"`, `"Dr. Claudia"`, `"Dr. Claudine"`, `"BS. Thái"`, `"BS. Khải"`, `"BS. Đại"`, `"Dr. Naim"`, `"Dr. Rainer"`, `"BS. Sơn"`, `"Dr. Haik"`, `"Dr. Otto"`, `"Dr. Gemma"`, `"Dr. Cody"`, `"BS. Trần Minh Hoàng"`, `"BAC-SI-01"`.
- **Đồng bộ 3 chiều `100%` (`69/69`, `0` lệch):** `ivn.decision.model._is_ai(x) == ivn.review.is_ai_actor(x) == ImplantVNLib.logic.workflow_gate.is_ai_actor(x)` trên toàn bộ tập mẫu. Ngoài ra 4 mẫu homoglyph Cyrillic / `Mn` / Hangul filler (`'\u0430i'`, `'\u0441odex'`, `'a\u034fi'`, `'\u3164'`) đều bị lớp cổng thứ nhất `_validate_reviewer` (allowlist bác sĩ) chặn `100%`.

### 2.4 `ivn/nav_export.py` & `ivn/xnav_case_export.py` (`AUDIT-V248 P2-1..P2-5`)

- **44 kịch bản tấn công kiểu dữ liệu, JSON, tràn số và hình học đều raise đúng `NavExportError` (`0` rò ngoại lệ thô, `0` thư mục rác trên đĩa khi bị từ chối):**
  - `bool` / `np.bool_`: `identifier=True` trên răng **FDI `18`** (`Universal == 1`, nơi `True == 1` trong Python), `identifier=False`, `row=True`, `col=True`, phần tử `bool` trong `transform.data`, `length=True`, `navident.fdi=True/False`, `collar_mm` chứa `bool`, `tol_mm=True`, `tol_deg=True`, `validate_fdi(True/False/"18"/18.0)`, `site_fdi="36"`, `diameter_mm=True`, `length_mm=True`, ma trận `SE(3)` `bool` hoặc danh sách lồng chứa `np.bool_(True)`.
  - Bọc lỗi `FrameError` & `OverflowError`: `A[3, 0] = 1e-12` (lọt dung sai `1e-9` của `validate_se3` nhưng bị `frames.inverse_rigid` từ chối) và phần tử số nguyên `10**400` đều bọc gọn vào `NavExportError`.
  - JSON độc hại ở cả `load_xnav_image_position` và `verify_xnav_research_package`: `NaN`, `Infinity`, `-Infinity`, khóa trùng (`"approval": "approved"` trước `"not_approved"`, `"requires_doctor_confirmation": false` trước `true`), `requires_doctor_confirmation: 1` (`int` thay vì `true`), JSON gốc `[]` / `"hello"` / `42`, `rec["value"]` dạng `dict` / `str` / `bool`, `values` dạng `list`.
  - Thể tích lỗi trong `export_xnav_research`: `volume` 2D `(4, 5)` **cả khi có và không có `image_affine_lps`**, `volume` 3D `dtype=bool`, `volume` chuỗi `"not_a_volume"`, `volume` rỗng `(0, 5, 6)`, `image_affine_lps="not-a-matrix"`.
  - Trực chuẩn hóa Gram–Schmidt IOP làm tròn: ở biên nhiễu `|r| = 1 + 9e-5`, `r · c = 9e-5 <= 1e-4`, ma trận hướng khôi phục đạt `max |DᵀD − I| = 0.00e+00`, `|det(D) − 1| = 0.00e+00`.
- **Chạy thực tế `scripts/slicer_nav_export_check.py` trên `PythonSlicer` 3.9.10 (`real_lower` & `real_upper`):**
  - `real_lower` (`450×550×550`, `0.2 mm`): `platform_mm = 2.93e-14`, `apex_mm = 2.93e-14`, `axis_deg = 0.0`, `navident_apex_mm = 4.77e-14`, `gpi_mm = 4.97e-14`; 20/20 ca hỏng fail-closed.
  - `real_upper` (`262×394×394`, `0.35 mm`): `platform_mm = 2.93e-14`, `apex_mm = 2.94e-14`, `axis_deg = 1.64e-15`, `navident_apex_mm = 5.64e-15`, `gpi_mm = 4.26e-14`; 20/20 ca hỏng fail-closed (`[NAV] PASS [PythonSlicer]`, exit `0`).

### 2.5 `pano_step.py` (Opus55 `#63`) & `ivn/guide_window.py` (`AUDIT-V242 P2-1` + `Sonnet P2-12`)

- **`pano_step._preview_config` + `render_panoramic` bất biến tịnh tiến Z:**
  - Tổng hợp (`planar_arch` và `nonplanar_z_arch` có `median(z) != mean(z)`): dịch đồng thời CBCT + điểm cung theo `Δz ∈ {+10.0, -15.0, +500.0, -1234.5} mm` cho **`|Δ z_min_mm| = 0.00e+00`**, **`|Δ z_max_mm| = 0.00e+00`**, **`max |Δ image| = 0.00e+00 GV`**, `max |Δ(z_mm_coords − Δz)| ≤ 2.27e-13 mm`.
  - Kiểm bẫy đại số `cfg_mid == arch_z_ref` (`vol_z ∈ [4, 28] mm`, `z = 8 mm` → `cfg = [-4, +20] mm`, `cfg_mid = +8 mm == z`) trên cả thể tích thẳng trục (`0°`) và nghiêng `SO(3)` (`12°`): `is_dedicated_world_window` vẫn `False`, `z_window_mode == "arch_relative"`, ảnh giữ đúng `[4.0, 28.0] mm`.
  - Thực nghiệm `PythonSlicer` 3.9.10 trên **`real_lower`** (`z_med = 33.80 mm`) và **`real_upper`** (`z_med = 5.60 mm`) với `Δz ∈ {+10, -15, +500} mm`: **`d_cfg_mm = 0.0`**, **`d_img_gv = 0.0`**, `d_zcoords_mm ≤ 1.49e-13 mm`; cung trượt ra ngoài FOV (`+500 mm` riêng cung) bị chặn đúng `PanoStepError`.
- **`ivn/guide_window.py`:**
  - Quét biên `_clip_aperture_z` tại `depth ± {1e-13, 0, 0.99e-12}` (giữ nguyên tam giác) vs `depth + {1.01e-12, 1e-6}` (cắt sạch `0` tam giác).
  - Tái hiện đúng phản ví dụ **`AUDIT-V242 P2-1`** (đáy túi mù phẳng nằm đúng trên `local_z = -half[2]` qua `50` phép dời cứng `SE(3)` ngẫu nhiên `SO(3) × [-150, 150]³ mm`): `_opening_profile` bắt gọn **`50/50` (`100%`)** bằng `GuideWindowError` (so với `47/50` trước `V2-66`).
  - `suggest_guide_curve`: 10/10 đầu vào hỏng (`not_a_curve`, `fdi` chứa `bool`/không khả duyệt, `site_fdi=True`, mốc `bool`, hướng lắp `bool`/`0`/`1e308`/`10**400`, đa giác tự cắt) đều raise `GuideWindowError` (hoặc giữ nguyên `GuideBodyError` theo hợp đồng cho đa giác suy biến diện tích `0`).

---

## 3. Bộ `pytest` đích, AST Python 3.9, cổng tĩnh & đối chiếu BSR/OSS

- **AST Python 3.9 (`ast.parse(..., feature_version=(3, 9))`):** **`9/9` tệp Python sửa/thêm PASS** (`[AST_39_OK]`), đồng thời chạy thực thi trực tiếp dưới `PythonSlicer` `3.9.10`.
- **Cổng tĩnh (chạy qua `resource_guard.py --kind python --wait`):**
  - `scripts/check_portability.py` → **`OK: 0 portability violations found.`**
  - `scripts/check_windows_readiness.py ivn slicer scripts` → **`Windows readiness: 266 files, 0 findings (advisory)`**
  - `scripts/check_wp_gate.py --repo "$PWD" --wp V2-66 --base 53d0e90` → **`OK: WP V2-66 passed anti-shortcut & anti-overfit gate.`**
  - `scripts/check_wp_gate.py --repo "$PWD" --wp V2-66 --base main` → **`OK: WP V2-66 passed anti-shortcut & anti-overfit gate.`**
- **Đối chiếu BSR & OSS trên đĩa:** Đã xác minh trực tiếp các tài liệu BSR (`R_B_registration_safety_L3.md` `BSP!0x140b888c0`/`0x140bacf40`/`0x1402ca560`; `R_H_insertion_nav_L3.md` §2.2 `XN!14016c440`/`0x140119920` `C=M·B`, §2.4 `NV!1401208c0`/`0x140110bc0` `R=A·M`; `K3_guide_dossier.md`) và mã nguồn OSS thật (`Dental-CBCT-Viewer/src/core/registration.ts`, `dentistry-implant-planner/worker/rtstruct.py`).
- **`pytest -q -n 1` trên 14 tệp đích (hợp của toàn bộ tệp yêu cầu trong đề bài và `V2-66_DONE.md`, qua `resource_guard.py --kind python --wait`):**
  ```text
  tests/test_v2_66_reg_p2v_p1_and_core_p2.py
  tests/test_v2_48_nav_export_frames.py
  tests/test_v2_58_guide_pipeline_p0_p1.py
  tests/test_v2_56_sinus_and_pano_p0_p1.py
  tests/test_v2_44_core_hardening_p2.py
  tests/test_v2_42_window_insertion_drillstop.py
  tests/test_v2_23_reg_p2v.py
  tests/test_decision_hardening.py
  tests/contracts/test_de01b_hardening.py
  slicer/ImplantVN/tests/test_pano_step.py
  tests/test_pano_extra.py
  slicer/ImplantVN/tests/test_guide_window_step.py
  tests/test_v2_20_window_inspection.py
  tests/test_options.py
  -> 586 passed, 4 skipped, 0 failed in 169.55s (0:02:49)
  ```
  *(Ghi chú kiểm chéo khi bật `IMPLANTVN_DEMO_BUNDLE_DIR`: 2 bài bundle thật của `test_v2_48_nav_export_frames.py` PASS 100% → `588 passed`; còn 2 bài `test_local_fit_landmarks_seed_p2v` trong `test_v2_44_core_hardening_p2.py` gọi `reg_step.propose_auto_registration` đang chờ nhánh song song `team/V2-62` `98fe795` khôi phục dải thân răng sau `V2-57`, hoàn toàn ngoài phạm vi tệp của `V2-66`.)*

---

## 4. Ghi nhận kỹ thuật P2 (0 P0 · 0 P1 · 3 P2 — không chặn merge)

1. **P2-1 (`ivn/guide_pipeline.py:1318-1322` — điểm rơi từ `n_curved` xuống PCA khi gọi `occlusal_axis` thuần đám mây điểm trên lát cắt cong bán phần lật ngang `>35°` kèm `reference_up_lps`):** Khi truyền đám mây điểm không có `faces` hở của cung cong bán phần (`_is_hollow_dental_arch=False` nhưng `is_valid_curved=True`, ví dụ `real_lower` `p50` hoặc `real_upper` `kennedy2`) bị lật `Rx(90°)` kèm `reference_up_lps=(0, 0, ±1)`, dòng 1318 thấy `|n_curved · ref| < cos(35°)` nhưng dòng 1321 đặt `n = None` và rơi xuống `v[:, k_star]` thay vì raise `GuidePipelineError` như `_is_hollow_dental_arch` (dòng 1274). Không ảnh hưởng bất kỳ luồng xuất máng Slicer nào vì Lớp 1 (`_verify_open_ios_orientation`) chặn `100%` lưới IOS hở lật/đảo (`UNKNOWN`) và Lớp 2 chặn `100%` trụ đi theo hàm lật (`12/12` `UNKNOWN`/`WARNING`), nhưng siết `is_valid_curved and abs(n_curved @ ref) < _OCCLUSAL_MAX_TILT_COS` sang raise `GuidePipelineError` sẽ giúp hàm `occlusal_axis` độc lập chặt đồng nhất trên cả đám mây điểm.
2. **P2-2 (`ivn/reg_p2v.py:38, 242-243` — `_OBS_SMOOTH_SIGMA_VOX = 3.0` tính theo đơn vị voxel trên lưới siêu thô `≥ 1.0 mm`):** Trên CBCT nha khoa chuẩn (`0.20..0.35 mm`) và cả bản gộp thô `2×` (`0.40..0.70 mm`), `obs_ratio` trên toàn cung và 16 lát cắt/ROI hẹp đều đạt `0.1729..0.5101` (`2.16×..6.38×` trên ngưỡng `0.08`). Tuy nhiên ở lưới rất thô `spacing = 1.0 mm` (`σ = 3.0 mm` vật lý), đoạn 3 răng tổng hợp hẹp `26 mm` bị làm mờ rãnh kẽ răng làm `obs_ratio` giảm còn `0.0902` (vẫn pass `> 0.08` nhưng biên hẹp `1.13×`). Có thể cân nhắc kẹp trần `sigma_vox = min(3.0, max(1.5, 1.0 / spacing_mm))` nếu về sau hỗ trợ CT y khoa lát dày `≥ 1.0 mm`.
3. **P2-3 (`ivn/guide_window.py:240, 468-477` — `RuntimeWarning` khi trừ mốc tràn `±1e308`):** Trong `_suggest_guide_curve`, `across = b - l` phát `RuntimeWarning: overflow encountered in subtract` trên đầu vào `±1e308` trước khi bị chặn fail-closed bằng `GuideWindowError` ở dòng 243; bọc `np.errstate(over="ignore", invalid="ignore")` sẽ giữ sạch cảnh báo dưới chế độ `-Werror`.

---

## 5. Phán quyết

**`VERDICT: PASS`** (`0 P0` · `0 P1` · `3 P2` ghi chú kỹ thuật không chặn merge). Nhánh `team/V2-66` (`7be9ce7`) giải quyết đúng bản chất toán học và an toàn kiểu dữ liệu của toàn bộ các mục `reg_p2v P1-1`, `guide_pipeline #64`, `pano_step #63`, và cụm `P2` lõi (`nav_export`, `xnav_case_export`, `decision/model`, `guide_window`), vượt qua kiểm thử đối kháng độc lập trên cả phantom giải tích lẫn 2 ca mẫu `real_lower`/`real_upper` trong `PythonSlicer` 3.9.10, sẵn sàng để Technical Lead gộp vào `main`.
