# AUDIT-V202R — tái thanh tra V2-02 (`267c711`, so với `f3881a0`; gốc `01db266`)

**VERDICT: FAIL** — chưa merge `team/V2-02` lên `main`. Còn 1 P1 (P1-1 mới sửa một phần). P1-2, P1-3, P2-1 đạt.
Ngày 14/12/2026, Claude (khác hãng với `codex8`), macOS. `import ivn` trỏ đúng worktree `AUDIT-V202R`. Không sửa code sản phẩm.

## P1 còn lại: chạm cạnh–cạnh đúng 0 mm vẫn ném lỗi
Hai hộp 2 mm xoay 30° (quanh X và quanh Y), hai cạnh chéo nhau chạm tại một điểm, tách nhau bởi một mặt phẳng; sau đó xoay và dời chung.

| 12 pose | `01db266` | `f3881a0` | `267c711` | đáp án |
|---|---|---|---|---|
| `evaluate_crown_contacts`, độ xuyên | 12 × 0 | 1 đúng, 11 `CrownError` | 1 đúng, 11 `CrownEvalError` | 0 |

`measure_mesh_contacts` cũng ném `Indeterminate boundary contact` (3/4 pose). `_boundary_overlap` (`ivn/crown.py`) mới thêm trục là pháp tuyến mặt; tiếp xúc cạnh–cạnh cần trục tích có hướng của hai cạnh (SAT). Hướng sửa: thử thêm `cross(cạnh_a, cạnh_b)` của các mặt biên, chặn số cặp.
Phạm vi: fail closed (ném lỗi, không trả số sai), và chạm đúng 0 mm hiếm trên lưới thật. Xếp P1 vì cùng lớp và cùng mức với P1-1 đã báo (hồi quy so với gốc) và được khai là đã sửa. Test: `test_edge_edge_tangency_measures_zero`, `test_evaluate_contacts_survives_edge_tangency` (xfail strict).

## P2 (không chặn)
- **Có sẵn từ `01db266`: `vtk_loop` trả sai mà không báo** khi toán hạng nhiều vỏ cắt nhau. Hộp rỗng trừ khối cắt thành: 508 thay vì 444 mm³ (mất hốc); phép hợp ca đủ vỏ: 516 thay vì 461. Một vỏ thì đúng; `vtk_boolean` và `sdf` đúng mọi ca. `vtk_loop` chọn được trên `prosthetic_panel.py` ("A/B"). Nên từ chối toán hạng nhiều vỏ hoặc kiểm thể tích. V2-02 không làm xấu thêm.
- P2-2..P2-5 của `AUDIT_V202.md` còn nguyên theo khai báo V2-02: viền răng thật ghép được 2/6 (real_lower), 0/6 (real_upper); làm sạch IOS và nối pipeline/UI chưa làm.

## P3
- Xuyên đúng `-1e-12 mm` (bằng ngưỡng số học): ném `CrownEvalError`; gốc trả 0. Có từ `f3881a0`. `+1e-12` và `0` mặt–mặt/cạnh–mặt đo đúng 0.
- `_sample_wall(..., profile=None, bottom_faces>0)` ném `TypeError`. Hiện không gọi tới được vì `audit_cervical_join` bắt buộc profile.
- Mẫu mặt trong phải nằm trên mặt trong sai số `10⁻¹²` mm; mẫu float32 lệch khỏi mặt bị từ chối (fail closed). Ca đúng bằng ngưỡng dày (0,50 = 0,50) bị chặn sau khi xoay do làm tròn.

## Đã kiểm, đạt
- `git diff team/AUDIT-V202..HEAD -- tests/test_audit_v202.py`: chỉ bỏ 5 decorator xfail, không đổi assertion. Diff không đụng `config/`.
- **P1-1 phần còn lại:** đỉnh–mặt, đỉnh–đỉnh nghiêng (bát diện 0/10/25/40°), cạnh–mặt 45/30/15°, khe ±0,1 mm đo đúng.
- **P1-2:** fuzz 6 họ × 600 (đúng thứ tự, chồng cao độ, zigzag, M/Z, lùi góc, mật độ 31/9) và 1500 viền bậc thang patch sạch (367 được nhận): dải ghép không sinh tự cắt hay mặt diện tích 0, bộ kiểm độc lập gồm cả chồng đồng phẳng. Viền đúng thứ tự 600/600 được nhận. Bờ đáy giữ nguyên từng bit. Ghi nhận: patch đầu vào tự cắt sẵn vẫn được nhận (hàm chỉ kiểm dải).
- **P1-3:** mão rỗng trần 0,49/0,50/0,99/1,00/1,2 mm, mẫu barycentric trên trần và thành hốc, 8 pose: khớp giải tích `10⁻⁹` mm, ngưỡng ±`10⁻⁶` đúng chiều. Mẫu trong hốc, ngoài vỏ bị từ chối; sát mặt ngoài 0,01 mm và 1 µm trên trần bị chặn.
- **P2-1:** 600 cấu hình vỏ lồng ngẫu nhiên × 4 phép: 1810 đúng thể tích, 230 từ chối đúng vì kết quả rỗng. Vỏ ngoài + hốc + vỏ rời cắt nhau, đảo thứ tự, 2 pose: `sdf` lệch trong lưới, `vtk_boolean` đúng tuyệt đối.
- Early-exit `box_bound` trong BnB là cận trên đúng; P3-1 và M2 giữ (test nhóm).

## Ca thật (PythonSlicer 3.9.10, UTF-8, ROI răng từ mask; hàng xóm/đối diện giả)
| | real_lower | real_upper |
|---|---|---|
| Mặt ROI → decimate | 13576 → 12218 | 13600 → 12240 |
| Sửa va chạm / hai nhãn / tiếp tuyến đỉnh | dịch 0,01; 0,11 và −0,29; 0 | như trái |
| Ghép contour 72/36, 31/9 | đạt, 0 tự cắt, thành mẫu 0,59 | đạt, 0 tự cắt, 1,04 |
| Contour 9/31 | từ chối: viền profile lệch quá khe niêm | như trái |
| Cắt lát ROI (bộ cắt của V2-02) | 2/6, dải 240, 0 tự cắt | 0/6 |

Phantom Ti-base: SDF 435,96246 mm³; `vtk_boolean`, `vtk_loop` 436,07544 (lệch 0,026%). Không chạy lại backend VTK trên ROI giao nhau (lỗi thoát native đã ghi ở AUDIT-V202).

## Test
`pytest -q -n 2` nhóm crown / crown_bottom / crown_eval / decimate / a1139 / v202 / v202r: 345 passed, 2 skipped, 4 xfailed; lượt bổ sung wp08 contract, guide_body, audit a1121..a1138: 371 passed. 0 fail.
`check_portability.py`: 0 vi phạm. Không chạy full suite, GUI, Windows. Không mở lại nguồn BSR/OSS (bài này không đổi thuật toán; dựa trên mục nguồn của `AUDIT_V202.md`).
