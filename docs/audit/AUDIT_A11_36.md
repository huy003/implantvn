# AUDIT-36: thanh tra độc lập `team/A11-36` (`667c50a`, diff so `team/AUDIT-34`)

RESEARCH ONLY. Thanh tra: Claude Sonnet 5.5 (`claude/pro`), 14/12/2026. Không sửa code sản phẩm; chỉ thêm báo cáo, probe, thư DONE.

## Kết luận: **PASS WITH FINDINGS**

- M1–M4 của AUDIT-34 được sửa cho đúng các ca đã nêu. Không thấy kết quả "an toàn giả" ở cổng va chạm.
- **N1 là hồi quy nặng của `resolve_collisions_bsr` khi không có `ThicknessProfile`: phải sửa trước khi nối vào pipeline/UI** (hiện chưa nối; `ivn/prosthetic.py` không truyền `collision_settings`). Fail-closed.
- N2 và N4 nằm trên đường margin một click **đã tới UI** (`prosthetic_step.py`): nên sửa sớm, bác sĩ vẫn phải duyệt đường biên.

## Đã kiểm và đạt
| Mục | Kết quả (mm, phantom tổng hợp nếu không ghi khác) |
|---|---|
| M1: trụ lỗ giữa bán kính 1–3,8, hai bộ tham số | Trục thẳng/nghiêng 5°, lệch 0/0,8: đúng bờ vai. Nghiêng 10°/20°: raise do vượt `max_axial_range_mm` (hợp lệ) |
| M4: mặt nhai nghiêng 0,05–0,20 × 12 phương vị | 48/48 đúng bờ vai (`97506f6` trả vòng nhai ở 0,10/0,15, `376c827` sai gần hết) |
| Vai nhiễu 0,02, hai mật độ lưới, hai seed | 24/24 đúng (hai bản cũ đa số raise hoặc sai ~1) |
| M2: bờ cổ nghiêng, trượt dọc thành (barycentric) | Test A11-36 và hai test AUDIT-34 đạt; đọc code: đo cả khe và độ dịch điểm neo |
| M3 trên `real_lower` 320.896 / `real_upper` 327.552 mặt | Chạm soi gương, chạm hai đỉnh cực trị (lệch ngang), trùng khít, xuyên/hở 0,005: đúng cả, ≤0,07 s. Không còn đường vét cạn trong `_overlaps` |
| Chạm khe chữ U (lõm, không có mặt phẳng tách) | `CrownError` trong 1 ms; `97506f6` cũng raise (0,5–0,9 s), không phải hồi quy. Hở 1e-3 → False, xuyên 1e-4 → True |

## Phát hiện
### N1 (hồi quy, chặn việc nối resolver): không profile thì gần như không dời được
`_cervical_weights` khoá **mọi đỉnh** của mọi mặt có `n·trục < -1e-12`. Thân răng thật cong hoặc nhiễu nên đỉnh nào cũng kề một mặt như vậy.
| Ca | `97506f6` | `667c50a` |
|---|---|---|
| Trụ vách đứng sạch, tiếp xúc bên nông | giải được, 7 bước | giải được |
| Cùng trụ, nhiễu 0,002 | giải được | ~96% vách bị khoá → `displacement limit` |
| Cầu r=5, tiếp xúc ngang xích đạo | giải được, 2 bước | `displacement limit` |
| `real_upper`, lân cận chạm nông, PythonSlicer | 2 bước, 0,010, 4,7 s | `displacement limit`, 25,5 s |
| `real_lower`, cùng cách dựng | `displacement limit` | `displacement limit` |

**N1b:** mức khoá là mẫu intaglio cao nhất; mẫu ở trần (bình thường với intaglio) khoá toàn bộ phần dưới trần, kể cả vùng tiếp xúc bên (lưới sạch cũng raise).
Gợi ý (chưa thử): chỉ coi là mặt đáy khi pháp tuyến chúc xuống đáng kể **và** nối với viền đáy; không suy mức cổ từ mẫu trần, hoặc bắt buộc profile.
Số `real_lower`/`real_upper` mode 0 trong `A11-36_DONE.md` dùng cách dựng khác, không mâu thuẫn: antagonist ở đỉnh nhai nằm ngoài vùng khoá.

### N2 (hồi quy, fail-closed): vai có thành trục thấp bị coi là chỏm
`_is_cap_click` cần một đỉnh cao hơn `snap + 0,484·run`. Vai rộng 1, thành trục **0,6**: click đúng bờ `[5,0,3]` raise (cả hai bộ tham số); `376c827`/`97506f6` đúng. Thành ≥0,8 đúng.

### N3: nhiễu nặng nay có thể trả vòng sai thay vì raise
| Nhiễu, cạnh lưới | `97506f6` (đúng/sai/raise) | `667c50a` |
|---|---|---|
| 0,03 · 0,2 | 0/18/30 | 45/0/3 |
| 0,03 · 0,35 | 0/0/48 | 45/3/0 |
| 0,04 · 0,2 | 0/0/48 | 32/7/9 |
| 0,04 · 0,35 | 0/0/48 | 24/23/1 |

"Sai" = lệch >0,3 (tới 1,09, sang góc lõm r≈3,9). `quality.flag_far_from_high_curvature` bật cả trên ca đúng nên không phân biệt được. Tổng thể vẫn tốt hơn bản cũ; mức 0,04 là nhiễu cao so với scan răng (đánh giá của tôi, chưa đo trên scan).

### N4: click đáy hố nhai rất sâu
Hố sâu 2,5 (đáy cao hơn bờ 1,5), preset sản phẩm: trả vòng góc lõm r=4, lệch 1,0, không lỗi. Hai bản cũ raise. Hố 0,5–2,0 đều raise ở mọi bản. Ca cực đoan.

### Ghi chú
Margin một click trên ROI răng nguyên (không có cùi mài, không có đáp án): 8/8 click fail-closed ở cả `97506f6` và `667c50a`. **Ca thật chưa chứng minh được M1/M4.**

## Test và cổng
- 7 file yêu cầu: **146 passed** (không còn xfail). `tests/test_audit_a1136.py`: **49 passed, 5 xfailed strict** (N1, N1b, N2, N3, N4).
- `check_portability.py`: OK, 0 violations. `import ivn` (venv chung và PythonSlicer) trỏ worktree AUDIT-36.
- Không chạy lại full suite (tiết kiệm quota; codex1 báo 3528 passed, tôi **chưa** xác nhận). Chưa chạy: GUI Slicer, Windows, nghiệm thu lâm sàng.
- Không mở lại BSR (3 tầng). OSS chỉ đối chiếu hằng `STEEP_WALL`/`TAPERED_WALL` trong DentCraft `margin.rs:33-34` (khớp). Trích dẫn BSR trong `A11-36_DONE.md` chưa được kiểm.
