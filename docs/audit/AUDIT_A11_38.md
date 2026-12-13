# AUDIT-38: thanh tra độc lập `team/A11-38` (`b0e4f2e`, diff so `team/AUDIT-36`)

RESEARCH ONLY. Thanh tra: Claude Sonnet 5.5 (`claude/pro`), 14/12/2026. Không sửa code sản phẩm; chỉ thêm báo cáo, probe, thư DONE.

## Kết luận: **FAIL**

Lý do duy nhất chặn: **P1**. Bản sửa N1 làm `resolve_collisions_bsr` không profile **dời viền thật mà báo `max_margin_displacement_mm = 0`**. A11-36 ở cùng ca thì raise. Resolver chưa nối vào pipeline/UI (`ivn/prosthetic.py` không truyền `collision_settings`), nên chưa ảnh hưởng người dùng.
Phần `ivn/margin_line.py` (N2, N3, N4) **đạt trên preset sản phẩm**, còn một từ chối oan mới (P2). Nếu Lead muốn tách, phần margin có thể nhận kèm ghi chú.

## P1 (nghiêm trọng, hồi quy): kiểm viền tự quy chiếu
`_cervical_weights` không profile chỉ khoá dải `min_wall_mm` trên đỉnh thấp nhất, cộng các mảng mặt chúc xuống >45° chạm dải đó. `resolve_collisions_bsr` lại đo độ dịch viền **chỉ trên các đỉnh đã khoá** (`weights == 0`), nên số báo luôn là 0. Trần `max_margin_gap_mm` cũng không áp khi `weights` khác `None`.

| Ca tổng hợp (viền nghiêng z=s·x, mép vát 62°, s=0,1–0,4) | A11-36 | A11-38: viền dịch / báo |
|---|---|---|
| intaglio r=3,5, hàng xóm x=4,97 | raise (20/20 tổ hợp) | **0,026–0,035 / 0** |
| intaglio r=2,5, x=4,8 | chưa chạy | **0,205–0,215 / 0** |
| intaglio r=2,5, x=4,6 | chưa chạy | **0,405–0,425 / 0** (vượt `max_margin_gap_mm` 0,35) |
| Đáy phẳng, một gai đáy sâu 1,2 mm (hạ mốc min) | chưa chạy | 0,028 / 0 |

Ca thật (PythonSlicer, mask răng từ DentalSegmentator, cắt nghiêng nhân tạo giả làm cổ, hàng xóm là bản soi gương lấn 0,008 mm): `real_lower` và `real_upper`, độ dốc cắt 0,3 và 0,8, vùng ±0,35 mm quanh mặt cắt **dịch 0,010 mm (33–83% số đỉnh), báo 0,0000**. Giới hạn: mặt cắt voxel có bậc thang, vùng đo gồm cả nắp đáy, không phải đường viền bác sĩ vẽ; chưa so A11-36 trên cách dựng này.

Gợi ý (chưa thử): không profile thì không được coi đỉnh đã khoá là "viền". Hoặc bắt buộc `ThicknessProfile` (raise), hoặc báo `None`/`UNKNOWN` cho độ dịch viền và đo trên toàn vùng có thể là cổ với trần `max_margin_gap_mm`. Không trả 0 (AGENTS §2.5).

## P2 (trung bình, mới): `_check_single_ridge` từ chối viền hợp lệ
Vai nhiễu 0, click đúng bờ: tiết diện gần vuông (superellipse mũ 10) và viền bậc 0,6 mm ở lưới 0,2 nay báo `deviates from the local ridge`. A11-36 trả đúng (sai ≤0,04 mm). Bậc hộp bên là hình dạng cùi mài thật. Fail-closed.
Elip 0,6–0,85, superellipse mũ 3–6, viền lượn sóng ±0,7, bậc 0,3 mm: đều đạt.

## P3 (nhẹ): nhiễu nặng nay bị từ chối nhiều hơn
Preset, nhiễu 0,04 mm, cạnh 0,2, 12 seed: A11-36 đúng 11/12, A11-38 đúng 4/12 (8 raise). Đổi lại 0 vòng sai (A11-36 có 5 vòng sai ở cạnh 0,35 và 0,15).

## P4 (ghi nhận): tham số test `bsr_params` (không chia cạnh)
Hố nhai sâu 3,0 mm vẫn có ca trả vòng sai 0,6–0,82 mm. Preset sản phẩm: không có vòng sai trong mọi ca hố 1,5–3,5 × nhiễu 0–0,03.

## Đã kiểm và đạt
| Mục | Kết quả |
|---|---|
| N1/N1b mục tiêu ban đầu | Trụ nhiễu và mẫu trần không còn khoá vách (test AUDIT-36 đạt) |
| Đáy phẳng nghiêng kín, không profile, `min_wall_mm` 0,05–2,5 | Viền 0 mm hoặc raise (20/20) |
| Đáy lõm vòm, lượn sóng ±0,5–2,5 (khối đặc) | Viền 0 mm hoặc raise |
| N2 thành vai thấp | Nay đúng từ 0,3 (r trên 4,7) và 0,5 (r trên 4,0); A11-36 raise. Thấp hơn vẫn raise, cả hai bản |
| N3, preset | Nhiễu 0,03/0,04 + xoay lẻ 7,3°: 36/36 đúng hoặc raise |
| N4, preset | Hố 2,5 không còn trả góc lõm lệch 1,0 |
| M3 chạm khít một mặt, xoay 0°/17,3° | Đúng cả xuyên lẫn hở 0,005 |

## Ca thật không profile (mask răng, không cắt)
`real_lower`: giải được 2 bước, 0,010 mm, ~29 s, đáy chóp 0 mm (cả hai phía). `real_upper`: cả hai phía `displacement limit` (~56 s). Đây là cách dựng của tôi, khác `A11-38_DONE.md` (ROI 41³); số của họ tôi chưa tái lập.

## Test và cổng
- 8 file có sẵn: **216 passed**. `tests/test_audit_a1138.py`: **88 passed, 8 xfailed strict** (P1 ×6, P2 ×2). `tests/test_a1138_crown.py` không tồn tại.
- `check_portability.py`: 0 vi phạm. `import ivn` (venv chung và PythonSlicer) trỏ worktree AUDIT-38.
- Chưa chạy: full suite (không xác nhận con số 3582 passed của thợ), GUI Slicer, Windows, nghiệm thu lâm sàng.
- Không mở lại BSR 3 tầng hay OSS; trích dẫn `BSR_READ`/`OSS_READ` trong `A11-38_DONE.md` chưa được kiểm.
