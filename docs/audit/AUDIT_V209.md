# AUDIT-V209: Thanh tra độc lập `team/V2-09` (`ccc3469`, gốc `01db266`)

VERDICT: PASS

Đủ điều kiện merge `team/V2-09` lên `main`. Không phát hiện lỗi P0/P1/P2; ghi nhận 2 quan sát phạm vi/P3 không chặn merge.

## 1. Phạm vi kiểm tra và đối chiếu môi trường

- Worktree thanh tra: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V209` (nhánh `team/AUDIT-V209`). Không sửa code sản phẩm (`ivn/`, `slicer/`, `config/`).
- `import ivn` trỏ đúng worktree ở cả hai môi trường:
  - `.venv` (Python 3.14.6): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V209/ivn/__init__.py`
  - `PythonSlicer` (3.9.10): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V209/ivn/__init__.py`
- `git diff --name-only 01db266..ccc3469`:
  - `ivn/geom/dicom_io.py`
  - `ivn/pano.py`
  - `ivn/seg_post.py`
  - `outputs/agent_mailbox/to_claude/V2-09_DONE.md`
  - `tests/test_v2_09_dicom_gantry_orient.py`

## 2. Đối chiếu 3 tầng BSR và mã nguồn OSS

- **BSR (`/Users/dinhphuhuy/Desktop/blue`):**
  - Tầng KB/shard: `x/kb/K1_dicom_dossier.md`, `x/kb/coverage_manifest.json`, `x/kb/exhaust/shards/{R-11_*,R-15_*,R-33_verify_R29_347.jsonl}`.
  - Tầng SQLite (`x/tech/functions.sqlite?immutable=1`): đối chiếu trực tiếp pseudocode `BlueSkyPlan.exe` (`140ad1cd0`, `14147c4c0`, `140d749e0`, `140d74620`, `140d74840`, `1410f6ac0`, `140d76e50`, `140d76ee0`, `140d4e2d0`). `140d75072` là địa chỉ bên trong `140d749e0`, `14279f098` là hằng `float32(0.1)` trong `.rdata` được `140d749e0` đọc (`DAT_14279f098`).
  - Tầng asset/archive: xác nhận tồn tại `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_CNNRuntime_models_models.xml` và `01_Original_Archive-004.7z`.
- **OSS (`~/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/`):**
  - `dicomLoader.ts`: sắp theo `ippZ`→`sliceLocation`→`instanceNumber`, chỉ `console.warn` khi lệch spacing/IOP, không xử lý gantry tilt hay Enhanced CT Functional Groups. `ivn/geom/dicom_io.py` an toàn hơn (fail-closed, kiểm 4 góc toàn slice `<= 0.01 mm`, chỉ resample vùng giao chung).
  - `toothSetup.ts`: `principalAxis` có dấu eigenvector bất định (cần `orientAxisByBone` giải nhập nhằng). `ivn/seg_post.py` (`arch_support_roi`) neo trục R→L theo `CBCT_LPS` và từ chối phản chiếu (`det < 0`).
  - `measureStats.ts` & `archDetect.ts`: đối chiếu phép lấy mẫu trilinear / MIP slab 6 mm (tách biệt hoàn toàn khỏi `slice_signal_seed` và ngưỡng `0.1f` của tensor phân đoạn).

## 3. Kết quả probe phản ví dụ độc lập (`tests/test_audit_v209.py`)

| Nhóm kiểm | Nội dung phản ví dụ | Kết quả |
|---|---|---|
| DICOM gantry tilt & Enhanced CT (`dicom_io.py`) | Đảo thứ tự file & frame Enhanced CT; tilt cực trị ±65° spacing bất đẳng hướng `(0.3, 0.7, 1.2)`; vùng ngoài giao chứa sentinel `30000` (không rò/không ngoại suy); sai số góc-IPP `0.008` (PASS) vs `0.012 mm` (IngestError); thiếu `GantryDetectorTilt` khi có shear; xung đột Shared vs Per-frame `CTAcquisitionDetailsSequence` & thiếu tag một frame; góc `±90°/95°/NaN/Inf`; trùng/thiếu lát; IOP không trực giao; affine `det < 0` bị `LabelMap`/`validate_voxel_affine`/`assert_rigid`/`pano` từ chối | 14/14 PASS |
| Arch ROI crop & CBCT_LPS (`seg_post.py`, `R-15`) | Ranh giới khe sau `59°` / `60°` (unchanged `ambiguous_horseshoe`) vs `61°` (`ESTIMATED`); ngưỡng `min(50 mm, 0.8*span)` từng chiều (`32` PASS vs `31` `insufficient_bilateral_span`); hòa thành phần rời hai bên & hòa hai khe đối xứng `120°`; hoán vị trục vòng `det = +1` bảo toàn từng voxel và affine; từ chối phản chiếu `det = -1` và `structure_role="hazard"` | 5/5 PASS |
| Pano signal (`pano.py`, `R33-02` & `R31-02`) | Hòa lát max voxel (lấy lát đầu `k=1`); cắt `float32->int32` (`0.99 -> 0` hòa row 0 fallback, `1.9 -> 1`); tràn `±2^31`, `NaN`/`Inf` trong `[:-1, :-1]` (`SegPostError`) vs ngoài biên hàng/cột cuối (bỏ qua); `nextafter` quanh `0.1f`; 6 dãy `int16` `R31-02` bị `slice_signal_seed` từ chối và `render_panoramic` không áp ngưỡng `0.1f` lên CBCT | 2/2 PASS |
| G1–G3 & cổng cũ | Kiểm chứng `ivn/safety_link.py`, `ivn/canal.py`, `ivn/guide_body.py`, `ivn/guide.py` không bị sửa trong diff V2-09; chạy `tests/test_audit_a1121_22.py` | 26/26 PASS |

## 4. Chạy thật trong `PythonSlicer` (3.9.10, UTF-8)

- `real_lower`: `shape=(450, 550, 550)`, nạp lại DICOM khớp bit-exact với `arrays.npz` & `volume_affine_lps`; dựng pano `(28, 86)`; `arch_support_roi` giữ nguyên `4,545,112/4,545,112` voxel (`status=unchanged`, `reason=insufficient_bilateral_span` do lồi cầu ngành lên hàm dưới cao hơn thân răng); `assign_fdi_numbers` khi bỏ `lower_teeth` trả `not_computable`; `slice_signal_seed` trên lát đông nhất trả `(317, 74)` nằm trong mask.
- `real_upper`: `shape=(262, 394, 394)`, nạp lại DICOM khớp bit-exact; dựng pano `(51, 86)`; `arch_support_roi` giữ nguyên `1,816,861/1,816,861` voxel (`status=unchanged`, `reason=insufficient_bilateral_span`); `assign_fdi_numbers` khi bỏ `upper_teeth` trả `not_computable`; `slice_signal_seed` trả `(172, 19)` nằm trong mask.
- Phantom Enhanced CT nghiêng trong `PythonSlicer`: `shape=(5, 13, 17)`, `max_position_error_mm = 2.51e-15`.

## 5. Quan sát ghi nhận (không chặn merge)

- **P3-1 (tidy-up `seg_post.py`):** `np.degrees(np.arctan2(-1e-17, 1.0)) % 360 == 360.0` khiến `bins` có thể chứa giá trị `360` ngoài `[0, 359]`. Do `bins` đã sắp thứ tự và `360 == 0 + 360`, phép tính `gaps` không sai kết quả thực tế (nếu `0` cũng có mặt thì `gaps[-1] = -1`), nhưng thêm `% 360` sau `astype(int)` sẽ gọn hơn.
- **P3-2 (phạm vi `arch_support_roi` trên CBCT có ngành lên/sọ):** Trên `real_lower` (`mandible`) và `real_upper` (`maxilla_skull`), vì điểm cực trị `height` nằm ở lồi cầu/xương sọ thay vì mặt nhai, lát `depth <= 20 mm` từ cực trị không đủ bề rộng hai bên nên hàm fail-closed (`unchanged`), không cắt mất cấu trúc thật. Đây là hành vi an toàn đúng theo phạm vi R-15 (mô hình có đế dày, không phải xương hàm kèm sọ/lồi cầu).

## 6. Kiểm tra tổng kết

- `pytest -q` (11 file: `test_dicom_ingest_k1`, `test_geometry`, `test_seg_post`, `test_wp02_pano`, `test_pano_extra`, `test_pano_step`, `test_seg_runner`, `test_fdi_assign`, `test_v2_09_dicom_gantry_orient`, `test_audit_v209`, `test_audit_a1121_22`): **226 passed, 44 warnings** (`34.69s`), trong đó `tests/test_audit_v209.py` đạt **21 passed**.
- `python scripts/check_portability.py`: `OK: 0 portability violations found.`
- `python scripts/check_wp_gate.py --wp AUDIT-V209 --base team/V2-09`: đạt `OK`.
