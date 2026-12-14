# AUDIT-V202R2 — kiểm chéo V2-02 `75bb75d` (diff `267c711..75bb75d`; gốc `01db266`)

**VERDICT: PASS** — `team/V2-02` đủ điều kiện merge lên `main`. P0: 0. P1: 0. P2 mới: 1 (không chặn).
Ngày 14/12/2026, Claude (khác hãng với `codex8`), macOS. `import ivn` trỏ đúng worktree `AUDIT-V202R2`. Không sửa code sản phẩm.

## P1 cạnh–cạnh: đã sửa
`measure_mesh_contacts` và `evaluate_crown_contacts`, pose ngẫu nhiên, dời ±250 mm, đảo toán hạng, hoán vị đỉnh và mặt.

| Ca | Đáp án | Đo |
|---|---|---|
| Cạnh chéo 30° và 45°, mỗi góc 60 pose | 0 | 0 đúng tuyệt đối |
| Nghiêng ngẫu nhiên 5–85°, hộp đều và lệch cạnh, 2 × 150 pose | 0 | 0 đúng tuyệt đối |
| +10⁻¹², +10⁻⁹, +10⁻⁶ | khe = d | đúng (sai số ≤10⁻¹²), xuyên 0 |
| −10⁻¹², −10⁻⁹ | xuyên ≤10⁻⁹ | từ chối `CrownEvalError` mọi pose |
| −10⁻⁶ | ≈7·10⁻⁷ | từ chối, hoặc 0,8–7·10⁻⁷; không bao giờ khe dương hay 0 |
| 45°, +0,1 | 0,1 | 0,1 |
| 45°, −0,1 | 0,0707106781 | 0,0706865–0,0707107 (xem P3) |

Tấn công thêm trần 32 cặp BVH: hộp chia 2–16 đoạn mỗi cạnh (chạm tại đỉnh lưới và lệch ngẫu nhiên), trụ chéo 8–64 cạnh, đỉnh nón bậc 4–64 chạm cạnh hộp và chạm đỉnh: 0 từ chối, 0 số sai. Cạnh trùng phương một phần: 0.
Fuzz 300 cặp hộp ngẫu nhiên × 6 mức khe × 2 API, đối chiếu SAT độc lập: 0 kết quả sai (khe/chạm đo đúng, −10⁻⁴ và −10⁻² báo xuyên, −10⁻⁹ từ chối).
Trục tích có hướng chỉ dùng để chứng nhận tách trên toàn bộ đỉnh của hai lưới, nên không thể biến vùng chồng thành khe.

## `vtk_loop` nhiều vỏ: đã sửa (PythonSlicer)
- Hộp rỗng + vỏ rời × khối cắt thành + khối trong hốc, 4 phép, đảo thứ tự, 2 pose: `vtk_loop` từ chối 16/16; `vtk_boolean` đúng 16/16 (461 / 4 / 445 / 12); `sdf` trong sai số lưới.
- Hai khối rời cùng cắt một khối: `vtk_boolean` đúng 4/4, `vtk_loop` từ chối 4/4.
- Một vỏ, một vỏ có đỉnh thừa, hốc + đảo lồng, vỏ rời: `vtk_loop` đúng.
- Vỏ dính nhau tại đỉnh hoặc cạnh (`count_components` đếm 1): cả hai backend từ chối, không trả thể tích.

## P2 mới (không chặn): chạm đúng 0 mm ở đỉnh cực trị hoặc chỗ lõm vẫn bị từ chối
Ném `CrownEvalError: Indeterminate boundary contact`:
- mặt hộp nằm trên đáy rãnh chữ U; cạnh hộp chạm đáy rãnh;
- `real_upper`: cạnh hộp chạm đỉnh cực trị của lưới răng, 1/36 ca (bậc đỉnh 7, 14 cặp; bỏ trần 32 vẫn vậy).

`f3881a0` và `267c711` cũng ném ở cả ba ca; `01db266` trả độ xuyên 0. `75bb75d` không gây ra. Nguyên nhân: bộ chứng nhận đòi một mặt phẳng tách toàn lưới theo trục lấy từ mặt và cạnh cục bộ. Khối lõm không có mặt phẳng như vậy; ở đỉnh lồi toàn cục, trục cần thiết có thể đến từ cạnh bao lồi không có trong lưới.
Vì sao P2: fail closed, không trả số sai; chỉ xảy ra khi |d| ≤ 10⁻¹² mm; lệch +10⁻⁹ đo được (đã kiểm ở hộp ngẫu nhiên). Đây là đánh giá của thanh tra; Lead có thể nâng mức. Hướng sửa: chứng nhận cục bộ theo từng cặp tiếp xúc thay vì mặt phẳng toàn lưới.
Probe: `tests/test_audit_v202r2.py::test_box_resting_on_groove_floor_measures_zero` (xfail strict).

## P3
- Độ xuyên 45° / 0,1 mm thấp hơn giải tích tối đa 2,4·10⁻⁵ mm ở một số pose. Nằm trong dung sai BnB `_BNB_TOL_MM = 5·10⁻⁵`; diff này không đổi phần đó. Báo cáo V2-02 ghi 0,0707106781 chỉ đúng cho các pose đã thử.
- Các P2/P3 còn mở của `AUDIT_V202.md` và `AUDIT_V202R.md` (làm sạch IOS, nối pipeline/UI, viền răng thật, VTK native) giữ nguyên.

## Giữ nguyên P1-2, P1-3, P2-1, P3-1, M2, G1–G3, ngưỡng vật liệu
`git diff 267c711..75bb75d` không đụng `config/`, `ivn/crown_bottom.py`, `ivn/crown_eval.py`, `ivn/mesh_decimate.py`. `tests/test_audit_v202.py`, `test_audit_a1139.py` không đổi.
`git diff team/AUDIT-V202R..HEAD -- tests/test_audit_v202r.py`: chỉ bỏ 3 decorator xfail, không đổi assertion.

## Ca thật (PythonSlicer 3.9.10, UTF-8; ROI răng từ mask, hàng xóm/đối diện giả)
| | real_lower | real_upper |
|---|---|---|
| Mặt ROI → decimate (q=0,2) | 13576 → 12218 | 13600 → 12240 |
| Sửa va chạm / hai nhãn / tiếp tuyến đỉnh | dịch 0,01; 0,11 và −0,29; 0 | như trái |
| Ghép contour 72/36, 31/9 | 0 tự cắt, thành mẫu 0,59 | 0 tự cắt, 1,04 |
| Contour 9/31 | từ chối (viền lệch quá khe niêm) | như trái |
| Cắt lát ngang (18 ca) | 18 từ chối, 0 tự cắt lọt | 18 từ chối |
| Cạnh hộp chạm đỉnh cực trị, 12 hướng × 3 ROI: 0 / +0,1 / −0,1 | 36 / 36 / 36 đo được, đúng | 35 (1 từ chối, P2) / 36 / 36 |

`measure_mesh_contacts` một nhãn trên ROI khoảng 12–17k mặt: trung bình 0,6–0,7 s.
Phantom Ti-base: SDF 435,96246 mm³; `vtk_boolean`, `vtk_loop` 436,07544 (lệch 0,026%).

## Test
`pytest -q -n 2` nhóm crown / crown_bottom / crown_eval / decimate / a1139 / v202 / v202r / v202r2: 430 passed, 2 skipped, 1 xfailed (200 s).
`check_portability.py`: 0 vi phạm. Không chồng file với `main` (`fefbab5`).
Một lượt full suite bị khởi chạy nhầm (glob lỗi) và đã dừng giữa chừng; không tính kết quả. Không chạy GUI, Windows, nghiệm thu lâm sàng. Không mở lại nguồn BSR/OSS (bài này không đổi thuật toán).
