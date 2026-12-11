# A10-08 DONE · BSP-M3-05 · team/A10-08
- Panel chọn seed MRML, ROI X/Y/Z và ngưỡng giá trị xám. Nếu chưa đặt implant, điểm mào đo theo hướng tới seed.
- Nối segment/RBH/cận trên vượt đáy đầu tiên và mô phỏng nâng xoang với chiều cao, bán kính, đường tiếp cận do bác sĩ nhập.
- Preset `ivn_synthetic_check` theo phantom IVN. Dossier BSR K5 chưa xác minh ngưỡng xoang. Labelmap và mặt xoang mang nhãn `draft_ai / ESTIMATED`.
- K11h giữ RBH `UNKNOWN` khi cận dưới là None. Số RBH tham khảo hiện riêng, yêu cầu bác sĩ xác nhận.
- `pytest -q slicer/ImplantVN/tests/test_sinus_step.py tests/test_sinus_extra.py tests/test_k11h_closing.py` → `74 passed in 2.83s`. Portability → 0 vi phạm.
| Phantom synthetic | Đáp án giải tích | Đo được |
|---|---:|---:|
| Voxel khí trong khoang được chọn | 2.366 | 2.366 |
| RBH tham khảo / cận K11h | 5,50 mm / UNKNOWN do ô hỗn hợp | 5,50 mm / UNKNOWN |
| Vượt đáy đầu tiên / cận K11 | 3,25 / 3,683013 mm | cận 3,683013 mm |
- Slicer 5.8.1 `python-real` 3.9.10 synthetic PASS. Seed RAS↔LPS, labelmap đúng affine qua transform cha, closed surface 2.128 mặt.
- GUI Qt headless bị Cocoa chặn. Chưa chạy R16 thật. Khi gắn shell gọi `register_sinus_step(session, layout)`, giữ panel để gọi `refresh()` và `dispose()`.
- Thư A10-08 tương thích Python của đợt trước còn trong lịch sử tại `a78e8f6`.
