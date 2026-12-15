VERDICT: PASS — P0: 0 · P1: 0 · P2: 5 (không chặn merge)

# AUDIT-V248: kiểm chéo độc lập `team/V2-48` (`a285403`, nền `main` `112f7aa`)

Ngày 15/12/2026. Thanh tra viên độc lập (Gemini 4 Neon Extra — kiểm chéo khác hãng với tác giả Anthropic Claude Sonnet 5.5 High) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248` (nhánh `team/AUDIT-V248`, xuất phát từ `team/V2-48` `a285403`, gốc `main` `112f7aa`). Không sửa mã sản phẩm hay tệp test (`ivn/`, `slicer/`, `scripts/`, `config/`, `tests/`); chỉ ghi và commit duy nhất tệp báo cáo này (`docs/audit/AUDIT_V248.md`).

Mức kiểm chứng:
- **Synthetic + probe phản ví dụ giải tích độc lập:** trên `.venv` (Python 3.14.6) và `PythonSlicer` (Python 3.9.10, numpy 1.26.4).
- **2 ca mẫu thật `real_lower`, `real_upper` trong `PythonSlicer` 3.9.10 và `Slicer 5.8.1` headless (có đối chiếu MRML `IJK->RAS->LPS`):** dùng bundle thật tại `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles` với pose **tổng hợp trong FOV** (không phải pose bác sĩ đặt; `RESEARCH ONLY / ESTIMATED`).
- **Chưa kiểm chứng:** máy trạm Windows thật, hiệu chuẩn thiết bị đích (XNav/Navident), và nghiệm thu lâm sàng.

## 1. Phạm vi diff và tính toàn vẹn nhánh

- **Đường dẫn nạp `ivn`:** cả `.venv` (3.14.6), `PythonSlicer` (3.9.10) và `Slicer 5.8.1` headless đều nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/__init__.py`.
- **`git diff --name-status main..HEAD` (5 tệp, `+1414 / -12` dòng — 0 sửa đổi ngoài phạm vi):**
  - `M` [nav_export.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/nav_export.py) (`+290 / -8`)
  - `M` [xnav_case_export.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/xnav_case_export.py) (`+81 / -4`)
  - `A` [V2-48_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/outputs/agent_mailbox/to_claude/V2-48_DONE.md) (`+11`)
  - `A` [slicer_nav_export_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/scripts/slicer_nav_export_check.py) (`+399`)
  - `A` [test_v2_48_nav_export_frames.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/tests/test_v2_48_nav_export_frames.py) (`+645`)
- **Xác nhận không chạm ngoài phạm vi:** không đụng `ivn/frames.py`, `slicer/`, `config/`, `tests/contracts/`, `tests/test_nav_export.py`, `tests/test_v2_13_nav_export_proto.py`, `tests/test_audit_v213.py`. Không có đổi dấu tọa độ `* -1` LPS↔RAS ngoài `ivn.frames` (`mrml_check` đi qua `ImplantVNLib.logic.mrml_bridge` → `ivn.frames`).
- **Kiểm xung đột merge:** `git merge-tree --write-tree main HEAD` → `b5d1686d2f4a4996439efed2433a9cfa78a3fba3` (sạch, 0 xung đột).

## 2. Đối chiếu toán học & BSR / OSS

- **XNav (`C = M · B`, BSR [R_H_insertion_nav_L3.md](file:///Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_H_insertion_nav_L3.md) §2.2 — `XN!14016c440`, `XN!140119920`):**
  - Với `y_bsp = -axis_lps`, `z_bsp = matrix_4x4[:3, 1]`, `x_bsp = y_bsp × z_bsp`, `M = [x_bsp | y_bsp | z_bsp | platform_lps + image_position]`, `B = [[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]]` trực giao tay phải (`B⁻¹ = Bᵀ`), `C = M·B = [x_bsp | -z_bsp | y_bsp | platform + image_position]`, cột `z` của `C` bằng `-axis_lps`, `det = +1`.
  - Giải ngược `xnav_decode_matrix`: `M = C·Bᵀ`, `platform = M[:3,3] - ip`, `axis = -M[:3,1]`, `apex = platform + axis·length`.
- **Sửa lỗi Navident (`R = A · M`, BSR [R_H_insertion_nav_L3.md](file:///Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_H_insertion_nav_L3.md) §2.4 — `NV!1401208c0`, `NV!140110bc0`):**
  - Khớp chính xác tài liệu BSR §2.4: `R = A·M` với `A = inversevolumetransform` (mặc định `I₄`, ghi rõ giả định trong trường `frame` và `inverse_volume_transform_4x4`) và `M` dựng **KHÔNG cộng `image_position`** (`_bsp_implant_matrix(im, (0.0, 0.0, 0.0))`).
  - `Collar = R·(0,0,0,1)`, `P1 = R·(0,1,0,1)`, `Apex = Collar - (P1 - Collar)·Length`, tương đương giải tích `Collar = A·platform`, `Apex = A·apex`, bất biến theo `image_position`.
  - Oracle giải tích độc lập trên 50 pose `SE(3)` + `A` ngẫu nhiên: `max_C = 2.00e-15`, `max_nv_collar = 0.00e+00`, `max_nv_apex = 3.69e-13 mm`.
- **Hình học DICOM (`dicom_geometry_from_affine` / `affine_from_dicom_geometry`):**
  - Khớp chuẩn DICOM PS3.3 C.7.6.2.1.1, [dicom_io.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/geom/dicom_io.py#L813-L860) và OSS [rtstruct.py](file:///Users/dinhphuhuy/Desktop/implant/opensource/dentistry-implant-planner/worker/rtstruct.py#L168-L172): `PixelSpacing = [spacing[1], spacing[0]]` (`[row_sp, col_sp]`), `IOP = [col_dir_i, row_dir_j] = [D[:,0], D[:,1]]`, `slice_normal = r × c`, `affine[:,0] = r·col_sp`, `affine[:,1] = c·row_sp`, `affine[:,2] = (r×c)·slice_sp`.
  - Chặt hơn OSS [dicomLoader.ts](file:///Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/dicomLoader.ts#L78-L98) (chỉ `console.warn`): fail closed (`NavExportError`) khi `det <= 0`, shear / gantry tilt chưa resample, spacing suy biến (`<= 1e-9`), `NaN`/`Inf`, hàng cuối sai.
- **Đối chiếu các bộ test cũ:** `test_nav_export.py`, `test_v2_13_nav_export_proto.py`, `test_audit_v213.py`, `test_e2e_plan_default_xnav.py` đều giữ nguyên và pass toàn bộ (không phá tương thích ngược, vẫn chặn đường thương mại `XNavUndecodedError`).

## 3. Kết quả probe phản ví dụ độc lập (`.venv` 3.14.6 & `PythonSlicer` 3.9.10)

Kết quả giống hệt nhau trên cả hai runtime:

| Nhóm probe | Phản ví dụ kiểm thử | Kết quả |
|---|---|---|
| BSR XNav + Navident (`R=A·M`) | 50 pose + `A` ngẫu nhiên `SE(3)` so với oracle đại số độc lập (không cộng `image_position` cho Navident) | PASS (`max_C=2.00e-15`, `nv_collar=0.00`, `nv_apex=3.69e-13`) |
| Trục ±Y gimbal-lock | `(0,±1,0)`, `(1e-12,1,0)`, `(0,-1,1e-12)`, biên `|z[1]| = 0.9 ± 1e-7` | PASS (`worst_mm=2.84e-14`, `worst_deg=1.42e-13`, `det=+1`) |
| `validate_se3` cốt lõi | 14 ca: `det=-1` (`diag(-1,1,1)`, `diag(1,1,-1)`, `diag(-1,-1,-1)`, Householder), `scale=1.001`/`0.999`/`1+2e-9`, squeeze `det=+1` `diag(1.001, 1/1.001, 1)`, shear `1e-3` & `2e-9` (`det=+1`), `NaN`/`Inf`, rank 2, hàng cuối `1e-6` | PASS (14/14 từ chối bằng `NavExportError`) |
| `validate_se3` biên phụ | `A[3,0]=1e-12` qua `navident_research_dict` → `xnav_roundtrip_report`, ma trận `bool`, số nguyên `10**400` | Ghi nhận **P2-2** (xem §4) |
| `validate_image_position` & preset | 11 giá trị hỏng (`None`, `NaN`, `±Inf`, `>1e5`, `bool`, chuỗi, sai độ dài) + biên `1e5` + preset JSON ép kiểu `[True, False, 0]`, `["0","0","0"]`, `"123"`, dict | `validate_image_position`: PASS (11/11 chặn); `load_xnav_image_position`: ghi nhận **P2-1** |
| DICOM geometry + gantry tilt 20° | Xoay cứng 20° + spacing dị hướng `(0.2, 0.35, 0.7)` (lệch `<1e-14`); gantry tilt 20° có shear chưa resample (từ chối); 7 cấu hình IOP/spacing/IPP hỏng (từ chối); IOP nhiễu `|r|=1+9e-5` trong `tol=1e-4` | Core & shear: PASS; IOP nhiễu không chuẩn hóa lại: ghi nhận **P2-5** |
| Biên dung sai `1e-6 mm` / `1e-6 deg` | Dịch `0.99e-6 mm` (đạt) vs `1.01e-6 mm` (chặn); xoay thuần Navident `0.9e-6 deg` (`apex_mm=1.64e-7`, đạt) vs `1.1e-6 deg` (`apex_mm=2.0e-7 < 1e-6`, chặn thuần theo góc); FDI 18 với `identifier=True` | Biên mm & deg: PASS; `identifier=True` cho FDI 18: **P2-2**; lỗi sót `+ IP_ANISO` ở test dòng 463: **P2-3** |
| `gpi_roundtrip_error_mm` | Khứ hồi chính xác `0.00e+00 mm`; kiểm phân biệt chuẩn L∞ vs L2 (`8e-10` vs `1.39e-9 mm`, đều `<< 1e-6 mm`) | PASS (ghi chú trong **P2-5**) |
| Tính nguyên tử khi bị từ chối & `verify_xnav_research_package` | 6 ca xuất bị từ chối → **0 tệp / 0 thư mục** được tạo trên đĩa; xóa nhãn `RESEARCH_ONLY.txt` bị chặn; JSON `[]` và khóa JSON trùng trong `xnav_research_RESEARCH_ONLY.json` | Atomicity & nhãn: PASS; ngoại lệ/khóa trùng: ghi nhận **P2-4** |

## 4. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 5 (không chặn merge — các điểm siết chặt đầu vào JSON/ngoại lệ/test phụ)**
  1. **P2-1 ([xnav_case_export.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/xnav_case_export.py#L40)):** `load_xnav_image_position` viết `N.validate_image_position(tuple(float(v) for v in rec["value"]), ...)`. Việc ép `float(v)` trước khi gọi `validate_image_position` vô hiệu hóa bước chặn kiểu của `_is_num`: tệp preset bị sửa thành `"value": [true, false, 0]` bị nhận thành `(1.0, 0.0, 0.0)`, `["0", "0", "0"]` thành `(0.0, 0.0, 0.0)`, `"123"` thành `(1.0, 2.0, 3.0)`, và `{"0": 1, "1": 2, "2": 3}` thành `(0.0, 1.0, 2.0)`. Cần truyền thẳng `rec["value"]` (kiểm `isinstance(..., list)`) vào `N.validate_image_position`. Không ảnh hưởng preset chuẩn `config/presets/nav_export_research.json` (`[0.0, 0.0, 0.0]`), và `NaN`/`Inf`/`>1e5`/thiếu trường vẫn bị từ chối.
  2. **P2-2 ([nav_export.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/nav_export.py#L804), [L916](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/nav_export.py#L916), [L936](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/nav_export.py#L936)):**
     - `validate_se3` cho phép sai số hàng cuối `<= tol` (`1e-9`), nên `A[3,0] = 1e-12` qua `validate_se3` và `navident_research_dict`, nhưng ngay sau đó `xnav_roundtrip_report` gọi `frames.inverse_rigid(...)` (kiểm `np.array_equal(m[3], [0,0,0,1])`) mà không bọc `FrameError` → rò `frames.FrameError` thay vì `NavExportError`.
     - `validate_se3` dùng `np.asarray(m, dtype=float)` nên chấp nhận ma trận 4×4 toàn `bool` và để lọt `OverflowError` với số nguyên `10**400` (không nằm trong `except (TypeError, ValueError)`).
     - `xnav_roundtrip_report` dòng 936 so `r.get("identifier") != fdi_to_universal(im.fdi)` không chặn `bool`, nên riêng răng FDI `18` (`Universal == 1`) chấp nhận `"identifier": true` (`True == 1` trong Python).
  3. **P2-3 ([test_v2_48_nav_export_frames.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/tests/test_v2_48_nav_export_frames.py#L463)):** Trong `test_report_tolerance_edges_mm_and_deg`, ca xoay `2e-6 deg` (dòng 456–465) còn sót `+ np.array(IP_ANISO)` từ bản Navident cũ trước khi sửa theo BSR, khiến `apex_mm` thực tế bị dịch `349.11 mm` (`99.93°`) thay vì `3.64e-7 mm` (`2.0e-6 deg`). Mã sản phẩm đã được probe độc lập xác nhận đúng (đạt ở `0.9e-6 deg`, chặn thuần theo góc ở `1.1e-6 deg` khi `apex_mm = 2.0e-7 mm < 1e-6 mm`), và dòng 448–451 cùng test cũng đã phủ nhánh `< 1e-6 mm` nhưng `> 1e-6 deg`.
  4. **P2-4 ([xnav_case_export.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/xnav_case_export.py#L72-L84), [L105-L113](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/xnav_case_export.py#L105-L113), [L129-L144](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/xnav_case_export.py#L129-L144)):**
     - `verify_xnav_research_package` gọi `json.loads` không có `object_pairs_hook=N._no_dup` → chấp nhận tệp `xnav_research_RESEARCH_ONLY.json` bị chèn khóa trùng (`"approval": "approved", "approval": "not_approved"`); nếu tệp là JSON không phải object (`[]`), dòng 144 ném `AttributeError` thay vì `NavExportError`.
     - Trong `export_xnav_research`, truyền `image_affine_lps="not-a-matrix"` hoặc `volume` 2D kèm affine hợp lệ ném `ValueError` thay vì `NavExportError` (vẫn fail-closed, 0 tệp ghi ra). Ngoài ra các tệp được ghi trực tiếp vào `dest_dir` sau `mkdir`, nên mọi lỗi kiểm định đều nguyên tử (0 thư mục/tệp), nhưng chưa có staging+rename cho lỗi I/O giữa chừng (đầy đĩa).
  5. **P2-5 ([nav_export.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/nav_export.py#L1015-L1024), [L970](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/nav_export.py#L970); [slicer_nav_export_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/scripts/slicer_nav_export_check.py#L127)):**
     - `affine_from_dicom_geometry` chấp nhận IOP nhiễu trong `tol = 1e-4` nhưng không chuẩn hóa/trực chuẩn hóa lại `r, c` (khác [dicom_io.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/geom/dicom_io.py#L808-L810)): với biên nhiễu `|r| = |c| = 1 + 9e-5`, góc khối `512×512×300` (`0.3 mm`) có thể trôi `0.0253 mm` (trong khứ hồi từ `dicom_geometry_from_affine`, `r, c` đã đơn vị tới `1e-16` nên lệch `0.00 mm`).
     - Ghi chú nhỏ: `gpi_roundtrip_error_mm` trả chuẩn L∞ (`np.max(np.abs(...))`) trong khi `xnav_roundtrip_report` trả chuẩn Euclid L2 (chênh tối đa `√3`, và `gpi_loads` đã khóa ở `1e-9 mm << 1e-6 mm`); `slicer_nav_export_check.py` tạo `tempfile.mkdtemp` trong thư mục tạm của hệ điều hành mà không dọn khi thoát (không ghi gì vào repo).

## 5. Lệnh kiểm chứng và kết quả nguyên văn

Mọi lệnh chạy trong `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248`:

### 5.1 Đường dẫn nạp `ivn` & merge-tree
```text
$ PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -c "import ivn, sys; print('python:', sys.version.split()[0], 'ivn:', ivn.__file__)"
python: 3.14.6 ivn: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/__init__.py

$ git merge-tree --write-tree main HEAD
b5d1686d2f4a4996439efed2433a9cfa78a3fba3
```

### 5.2 Pytest (`.venv`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-q -n 1`)
Không đặt `IMPLANTVN_DEMO_BUNDLE_DIR` (đúng nguyên văn lệnh checklist — 2 test bundle thật trong `test_v2_48_nav_export_frames.py` tự skip):
```text
$ PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1 tests/test_v2_48_nav_export_frames.py tests/test_nav_export.py tests/test_v2_13_nav_export_proto.py tests/test_audit_v213.py tests/e2e/test_e2e_plan_default_xnav.py
248 passed, 2 skipped in 34.68s
```
Có đặt `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles` (chạy luôn 2 test affine/pose ca thật):
```text
250 passed in 22.64s
```

### 5.3 `scripts/slicer_nav_export_check.py` trên `PythonSlicer` (3.9.10)
```text
$ LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONPATH="$PWD" IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles /Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer scripts/slicer_nav_export_check.py --repo "$PWD"
No module named 'logic'
[NAV] mode=PythonSlicer python=3.9.10 numpy=1.26.4 ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/__init__.py
[NAV] descriptor: ImplantPB=23 + PlanPB=47 = 70 truong (khop R-13-02)
[NAV] real_lower: shape_kji=(450, 550, 550) spacing_ijk=[0.2, 0.2, 0.2] IPP=[0.0, 0.0, 0.2] normal_dev=0.00e+00 dicom_corner_roundtrip=0.00e+00 mm
[NAV] real_lower: 5 goi, sai so lon nhat: {'platform_mm': '2.93e-14', 'apex_mm': '2.93e-14', 'axis_deg': '0.00e+00', 'navident_platform_mm': '0.00e+00', 'navident_apex_mm': '4.77e-14', 'navident_axis_deg': '1.53e-13'}
[NAV] real_lower: GPI 4 marker x 10 frame ngau nhien: roundtrip max 4.97e-14 mm; det=-1 va scale=1.1 bi tu choi
[NAV] real_lower: 20 ca fail-closed (affine det<0/NaN/suy bien/shear, image_position NaN/1e9/thieu, truc 0, det=-1, scale=1.1, goi bi sua) deu bi tu choi, khong ghi thu muc
[NAV] real_lower: ShellSession chua duyet -> export_xnav_research bi WorkflowGateError cho 3 actor; ReviewGraph bat bien; AI khong duyet duoc
[NAV] real_upper: shape_kji=(262, 394, 394) spacing_ijk=[0.35, 0.35, 0.35] IPP=[-68.95, -68.95, -45.5] normal_dev=0.00e+00 dicom_corner_roundtrip=0.00e+00 mm
[NAV] real_upper: 5 goi, sai so lon nhat: {'platform_mm': '2.93e-14', 'apex_mm': '2.94e-14', 'axis_deg': '1.64e-15', 'navident_platform_mm': '0.00e+00', 'navident_apex_mm': '5.63e-15', 'navident_axis_deg': '3.21e-14'}
[NAV] real_upper: GPI 4 marker x 10 frame ngau nhien: roundtrip max 4.26e-14 mm; det=-1 va scale=1.1 bi tu choi
[NAV] real_upper: 20 ca fail-closed (affine det<0/NaN/suy bien/shear, image_position NaN/1e9/thieu, truc 0, det=-1, scale=1.1, goi bi sua) deu bi tu choi, khong ghi thu muc
[NAV] real_upper: ShellSession chua duyet -> export_xnav_research bi WorkflowGateError cho 3 actor; ReviewGraph bat bien; AI khong duyet duoc
[NAV] SUMMARY {"real_lower": {"apex_mm": 2.93e-14, "axis_deg": 0.0, "gpi_mm": 4.974e-14, "navident_apex_mm": 4.766e-14, "navident_axis_deg": 1.527e-13, "navident_platform_mm": 0.0, "platform_mm": 2.93e-14}, "real_upper": {"apex_mm": 2.935e-14, "axis_deg": 1.639e-15, "gpi_mm": 4.263e-14, "navident_apex_mm": 5.635e-15, "navident_axis_deg": 3.206e-14, "navident_platform_mm": 0.0, "platform_mm": 2.93e-14}}
[NAV] PASS [PythonSlicer]
```
(exit `0`)

### 5.4 `scripts/slicer_nav_export_check.py` trên `Slicer 5.8.1` (headless)
```text
$ LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONPATH="$PWD" IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles /Users/dinhphuhuy/Applications/Slicer.app/Contents/MacOS/Slicer --no-splash --no-main-window --python-script scripts/slicer_nav_export_check.py --repo "$PWD"
[NAV] mode=Slicer 5.8.1 (headless) python=3.9.10 numpy=1.26.4 ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V248/ivn/__init__.py
[NAV] descriptor: ImplantPB=23 + PlanPB=47 = 70 truong (khop R-13-02)
[NAV] real_lower: Slicer 5.8.1 MRML IJK->RAS->LPS corner err 0.00e+00 mm; goi xuat tu affine MRML: platform 0.00e+00 mm apex 0.00e+00 mm axis 0.00e+00 deg
[NAV] real_upper: Slicer 5.8.1 MRML IJK->RAS->LPS corner err 0.00e+00 mm; goi xuat tu affine MRML: platform 2.93e-14 mm apex 2.94e-14 mm axis 1.64e-15 deg
[NAV] SUMMARY {"real_lower": {"apex_mm": 2.93e-14, "axis_deg": 0.0, "gpi_mm": 4.974e-14, "navident_apex_mm": 4.766e-14, "navident_axis_deg": 1.527e-13, "navident_platform_mm": 0.0, "platform_mm": 2.93e-14}, "real_upper": {"apex_mm": 2.935e-14, "axis_deg": 1.639e-15, "gpi_mm": 4.263e-14, "navident_apex_mm": 5.635e-15, "navident_axis_deg": 3.206e-14, "navident_platform_mm": 0.0, "platform_mm": 2.93e-14}}
[NAV] PASS [Slicer 5.8.1 (headless)]
```
(exit `0`)

### 5.5 Portability, Windows Readiness & WP Gate
```text
$ PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py
OK: 0 portability violations found.

$ PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"
Windows readiness: 256 files, 0 findings (advisory)

$ PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --repo "$PWD" --wp V2-48 --base main
OK: WP V2-48 passed anti-shortcut & anti-overfit gate.
```
