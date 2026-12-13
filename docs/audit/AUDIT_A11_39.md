# AUDIT-39: thanh tra độc lập `team/A11-39` (`93f4956`, diff so `team/AUDIT-38`)

RESEARCH ONLY. Thanh tra: Claude Sonnet 5.5, 14/12/2026. Không sửa code sản phẩm; chỉ thêm báo cáo, probe, thư DONE.

## Kết luận: **PASS WITH FINDINGS**

P1 và P2 của `AUDIT_A11_38` đã xử lý. Không thấy đường nào còn trả `max_margin_displacement_mm = 0` khi viền hoặc mép vát dịch. Còn ba phát hiện P3, không cái nào chặn merge chuỗi A11-34..39.

## P1: resolver không profile (`ivn/crown.py`)
Đọc `_cervical_weights` và `resolve_collisions_bsr`:
- Mọi đỉnh đến đỉnh đáy cao nhất bị khoá. Mọi mặt hướng xuống được đo mỗi bước và số báo là độ dịch lớn nhất trên tập đó, chặn theo `max_margin_gap_mm`.
- Mảng đáy rời dải cổ, hoặc không có mặt đáy, thì raise. Mẫu trong thưa thì đo toàn bộ đỉnh.
- Nhánh có profile không đổi: vẫn đo viền bằng `margin_seal_gap_mm`.

| Probe | Kết quả |
|---|---|
| Đáy phẳng, mép vát 62° lên viền cao hơn đáy | A11-38: viền dịch 0,035, báo 0, trần 0,02 không chặn. A11-39: báo 0,035, trần 0,02 raise |
| Đáy phẳng nghiêng 0,1 / 0,3 / 0,6, hàng xóm lấn 0,03 và 0,2 | Viền 0, báo 0 |
| Đáy nghiêng 1,0 (không còn mặt nào được coi là đáy) | Raise |
| Vỏ rỗng mép vát, gai đáy (probe AUDIT-38) | 6/6 raise |

Ca thật (PythonSlicer UTF-8, mask răng DentalSegmentator, ROI 41³, Loop ×1, cắt nghiêng nhân tạo làm cổ, hàng xóm soi gương lấn 0,008 mm):
- Không profile, `real_lower` + `real_upper`: 24/24 lượt trên hai ROI mỗi ca (không cắt và cắt dốc 0,3/0,8, hai chiều trục) raise `requires a thickness profile`. Không có số 0 giả.
- Có profile (vòng 48 điểm lấy gần mặt cắt), 8 lượt: 3 giải được 0,010–0,035 mm, vùng quanh viền dịch 0, báo 0; 5 raise `displacement limit`.

Giới hạn: mặt cắt trên mask voxel, không phải đường viền bác sĩ vẽ; ROI có thể chứa nhiều hơn một răng.

## P2: `_check_single_ridge` (`ivn/margin_line.py`)
Vai sạch, preset sản phẩm, click 24 vị trí quanh vòng (đúng = lệch <0,3 mm):

| Hình | A11-36 đúng / từ chối / sai | A11-38 | A11-39 |
|---|---|---|---|
| superellipse 10 và 20 | 24/0/0 | 0/24/0 | 23/1/0 |
| bậc 0,6 / 1,0 / 1,5 | 17/0/**7** | 0/24/0 | 17/7/0 |

Trụ sạch và superellipse 2, 4 vẫn đạt. A11-36 trả vòng sai ở 7 vị trí đối diện bậc; A11-39 từ chối đúng các vị trí đó.

**Không mở lại N3/N4:** quét 680 ca (480 ca nhiễu 0,01–0,06 xoay lẻ, 200 ca hố 1,5–3,5 mm; hai bộ tham số). So A11-38, A11-39 không nhận thêm vòng nào. Số vòng sai giống hệt.

## Phát hiện còn lại
- **P3-1 (hình học, có từ A11-38):** đường không profile khoá đến đỉnh đáy cao nhất rồi dịch đủ biên độ ngay phía trên, không có dải chuyển tiếp. Đáy nghiêng 0,3: bậc 0,205 mm trên một cạnh dài 0,36 mm. Gợi ý (chưa thử): cho dải smoothstep bắt đầu từ cao độ đó. Probe `xfail strict`.
- **P3-2 (phạm vi):** trên mask răng thật và vỏ mão rỗng, đường không profile luôn raise. Thực tế resolver chỉ dùng được khi có `ThicknessProfile`; khi nối pipeline phải truyền profile. Fail-closed. `ivn/prosthetic.py` hiện chưa truyền `collision_settings`.
- **P3-3 (UI, fail-closed):** một số click hợp lệ vẫn bị từ chối: superellipse 10/20 ở 330° (A11-36 đúng); bậc ở nửa đối diện (không bản nào đúng); nhiễu từ 0,02 mm bị từ chối nhiều hơn. Người dùng phải đặt thêm điểm.
- Ghi nhận, có từ trước: `bsr_params` còn 6/340 vòng sai (giống A11-38); preset từ chối 100/100 ca hố trong lượt quét này.

## Test và cổng
- 9 file được giao: **296 passed**. `tests/test_audit_a1138.py` không còn marker `xfail`.
- `tests/test_audit_a1139.py` (mới) + `test_audit_a1138.py`: **101 passed, 1 xfailed strict** (P3-1).
- Full suite pre-merge (`-n 6 --dist loadfile tests slicer/ImplantVN/tests`): **3683 passed, 43 skipped, 1 xfailed**, 8 phút 44 giây.
- `check_portability.py`: 0 vi phạm. `import ivn` (venv chung và PythonSlicer) trỏ worktree AUDIT-39.
- Chưa chạy: GUI Slicer, Windows, nghiệm thu lâm sàng. Không mở lại BSR 3 tầng hay OSS; trích dẫn `BSR_READ`/`OSS_READ` trong `A11-39_DONE.md` chưa được kiểm.
- `main` đã đi trước gốc nhánh (R-33, R-34); `git merge-tree` thử với `main` không xung đột. Full suite dưới đây chạy trên nhánh, chưa chạy trên kết quả merge.
