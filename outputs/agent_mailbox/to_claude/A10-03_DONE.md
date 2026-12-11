# A10-03 DONE — BSP-M3-04 trên `team/A10-03`
- Kiểm chứng synthetic trên nền nhánh `a426f8b`. Hồ sơ E2E A10-03 cũ còn ở `5f6fc3f`.
- Bước 3 thêm, xóa và kéo fiducial theo thứ tự, đổi bán kính, dựng tube VTK và đo cận dưới khoảng cách implant qua `ivn.canal`. Sai frame hoặc hình học suy biến xóa tube và kết quả đo.
- Preset khởi tạo 1,25 mm từ ví dụ đường kính 2,5 mm, luôn cần bác sĩ xác nhận. Dùng spline centripetal của `CanalPath` theo đối chiếu K17 §5b. [Blue Sky Plan User Manual](https://blueskybio.com/caffeine/uploads/files/docs/BlueSkyPlan51Usermanual.pdf#page=76)
- Lead gắn `attach_canal_panel(layout, self.session, self._actor_id, self.refresh)` tại Bước 3. Gọi `panel.refresh()` khi shell refresh và `panel.approval_blocker()` trước khi duyệt Bước 3. `register_canal_step` cung cấp metadata registry.
- Pytest mục tiêu `.venv` → `73 passed, 2 skipped`. Suite `slicer/ImplantVN/tests` → `152 passed, 2 skipped`. Portability → `0 violations`. Kiểm cú pháp Python 3.9 đạt.
- Pytest toàn repo `.venv` → `2826 passed, 22 skipped, 44 warnings in 1713.90s (0:28:33)`.
- `PythonSlicer -m pytest` báo `Application is NOT executable` với `python-real`. Chạy qua `python-real` 3.9 với VTK/MRML của Slicer 5.8 → `15 passed`. Slicer GUI headless dừng ở lỗi kết nối pasteboard macOS.
- Tube VTK synthetic 16 điểm điều khiển, 71 mẫu spline và 4540 tam giác → 2,81 ms/lần dựng trên Mac.

| Phantom | Giải tích (mm) | Đo được (mm) |
|---|---:|---:|
| Spline đoạn cong `u=0.25` | `(2.09375, 0.40625, 3)` | `(2.09375, 0.40625, 3)` |
| Bán kính tube / clearance song song | `1.25 / 2.75` | `1.25 / 2.75` |
| Clearance sau kéo / tăng bán kính 1 mm | `−2.221 / −3.221` | `−2.221 / −3.221` |
