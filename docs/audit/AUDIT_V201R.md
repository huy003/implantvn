# AUDIT-V201R: tái thanh tra `team/V2-01` tại `e9aeff9`

Ngày 14/12/2026. Người kiểm: Claude (Sonnet 5.5), khác hãng với thợ viết (Codex3). Không sửa `ivn/`, `slicer/`, `config/`.
`import ivn` trỏ worktree `AUDIT-V201R` ở cả `.venv` và PythonSlicer.

## VERDICT: FAIL (một lỗi còn lại, F3R; chưa merge `main`)

F1, F2, F4 đạt. F3 mới sửa được gần gốc tọa độ: backend NumPy vẫn từ chối biên chữ nhật thẳng hàng mà `main` đóng đúng,
khi lưới nằm cách gốc từ 100 mm (cạnh biên 0,1 mm) hoặc biên lệch 1e-12..1e-10 mm. Đây là hồi quy so với `main`, hướng
fail closed (không xuất lưới sai). Hai ca thật không gặp.

## F3R · P1 · `ios_close._fill_small_loops`
Phép thử lồi `turns >= -tol` dùng `tol = 64 eps * cạnh²`. Nhiễu tọa độ sau tư thế cỡ `eps * |tọa độ|`, không tỉ lệ với cạnh.
Vòng lồi bị coi là lõm, rơi sang cắt tai, sinh mảnh diện tích ~5e-16 mm², rồi `check_patch` bác
("mặt vá lỗ nhỏ tự cắt hoặc chồng đồng phẳng").

Số tư thế đóng được / 60 (NumPy; `.venv` và PythonSlicer cho cùng bảng, lệch 1 ca). Mọi kết quả đóng được của cả hai bản
được chấm bằng cùng bộ kiểm của `e9aeff9` (kín, hướng, thể tích, tự cắt kể cả `check_patch`).

| Đầu vào | `main` (mã nền) | `e9aeff9` |
|---|---:|---:|
| 1 x 0,5 mm, biên chia 4, dời 100 / 200 / 500 mm | 60 / 60 / 60 | 47 / 40 / 32 |
| 1 x 0,5 mm, biên chia 10, dời 100 / 200 / 500 mm | 60 / 60 / 60 | 44 / 43 / 35 |
| 4 x 2 mm, biên chia 6, lệch 1e-12 / 1e-10 mm | 60 / 60 | 30 / 28 |

Ai bị ảnh hưởng: `logic/ios_close_step.py` (preset `auto` = NumPy) và lần thử lại NumPy của `guide_pipeline._close_scan`.
Đường pipeline chạy VTK trước, và VTK đóng đủ 60/60 các ca float64 trên.

Gợi ý đã thử trên bản sao tạm: chỉ giữ điều kiện quạt `np.all(np.cross(p, edges) @ normal > 0)`, bỏ `turns >= -tol`.
Bảng trên thành 60/60 ở mọi dòng; 7 file test cộng probe mới đạt 171 passed, 5 skipped với `--runxfail` (`.venv`).
Vòng L/U chia nhỏ không kém hơn bản `e9aeff9`. Riêng float32 không dời, chia 10: từ chối tăng 18 -> 30, lưới tự cắt
được nhận giảm 7+2 -> 5. Thợ sửa cần tự xác nhận trên PythonSlicer.

## Đã chọc và đạt
- `tests/test_audit_v201.py`: so `4b9347e..e9aeff9` chỉ gỡ 6 decorator xfail; không assertion nào bị đổi.
  Trong test V2-01 thêm ca chồng `1 - 1e-10`, không nới.
- F1: oracle số hữu tỉ, tỉ lệ 1e-9..1e8, tam giác mảnh `h/L` 0..1e-6, xoay ngẫu nhiên, dời tới 1e6: sai tương đối <= 2e-9
  (ở 1e6), thường <= 1e-15. Ca thẳng hàng ngoài đầu đoạn: `29acadc` sai tới -6,7 L, `e9aeff9` <= 1e-15 L.
- F2: mặt diện tích 0 ở đầu/giữa/cuối không còn làm hỏng đếm tự cắt và vá; `close_open_scan` ném `IOSCloseError`.
  `F` rỗng: `(0, 0)` / `MeshOpsError` / `IOSCloseError`.
- F4: vá DP đạt 60/60 mọi ca float64 ở trên, gồm L/U chia 4 và 10.

## Ghi nhận, không chặn
- P3 (F1): tam giác `h` 1e-14..1e-11 mm, điểm nằm đúng trên đường thẳng: 20000 ca, lệch lớn nhất +0,0032 mm (L = 2,3).
  `29acadc` cũng vậy; không có ý nghĩa vật lý.
- P3 (F2): với mặt diện tích 0, lỗi nay là "vòng vá suy biến hoặc tự cắt", mất lời nhắc làm sạch của `main`.
- Có sẵn ở `main`: lưới lệch 1e-9..1e-8 mm hoặc làm tròn float32 có thể "đóng được" trong khi `self_intersections` trên
  kết quả vẫn > 0 (cặp xem thử là hai mặt bên đầu vào, không phải mặt vá).

## Lệnh đã chạy
- pytest 7 file (gồm `test_audit_v201.py`) + `test_audit_v201r.py`: `.venv` 168 passed, 5 skipped, 3 xfailed;
  PythonSlicer 174 passed, 1 skipped, 3 xfailed. 3 xfail là F3R (`strict=True`).
- `bench_a11_21_guide_speed.py` 0,23 mm, ESTIMATED / RESEARCH ONLY, đường mặc định và ép NumPy, cùng số liệu:

| Ca | tam giác | kín / tự cắt | dày tối thiểu | giây (mặc định / NumPy) |
|---|---:|---|---:|---|
| real_lower | 38496 | kín, 0 | 2,6383 mm | 27,0 / 25,6 |
| real_upper | 49036 | kín, 0 | 2,6221 mm | 20,8 / 20,5 |

- `check_portability.py`: 0 vi phạm. Không chạy toàn bộ bộ test, Windows, UI tay, lâm sàng.
