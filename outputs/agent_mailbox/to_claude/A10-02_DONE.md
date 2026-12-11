# A10-02 / A10-04 DONE — BSP-M2-03 / BSP-M2-04
- Nhánh `team/A10-02`, gốc `a78e8f6`. Kiểm chứng **phantom synthetic** trên macOS và MRML Slicer 5.8.
- Bước 5 có MPR bám transform của `implant_edit`, góc xoay quanh trục và độ sâu riêng lát ngang. Thước CBCT_LPS dùng Markups 2D/3D.
- BSR R-C §B dùng voxel gần nhất. Mẫu dọc trục gắn `RAW_INTENSITY / UNCALIBRATED (ESTIMATED)`; ngoài biên báo lỗi.
- Form `BoneQualityAssessment` do bác sĩ ký, có `user_edited=True` và `requires_doctor_confirmation=True`. Ghi trạng thái `edited_by_clinician`.
- Lead gắn `attach_reslice_measure_panel(self, layout)` ở Bước 5, gọi `panel.refresh()` sau panel sửa implant và `panel.dispose()` khi đóng. Có `register_reslice_measure_step` cho logic.
- Ca thật cần Lead nối `pose_provider` hoặc `session.plan_edit` và mở Bước 5 qua cổng hiện hành. Form giữ trong phiên; Lead nối lưu hồ sơ nếu cần.
- `pytest -q slicer/ImplantVN/tests/test_reslice_measure_step.py tests/test_bone_quality.py tests/test_portability.py` → **190 passed in 0.90s**.
- Cùng bộ test qua Slicer `python-real` 3.9.10 → **190 passed in 3.16s**. `scripts/check_portability.py` và scan ba file mới → **0 vi phạm**.
- MRML thật 5.8/Python 3.9.10/VTK 9.2, envars của launcher, `LANG=C` → PASS 3 ma trận SliceToRAS và callback transform.
| Probe synthetic | Giải tích | Đo được |
|---|---|---|
| MRML xoay, tịnh tiến, lát ngang | 30°→120°, +0.5 mm, 4 mm | 30°→120°, +0.5 mm, 4 mm |
| Thước dài, góc và mẫu voxel | 5 mm, 45°, 12/212/412 | 5 mm, 45°, 12/212/412 |
- Còn kiểm widget Qt trong Slicer, Windows và nghiệm thu ca thật R46/R16 sau khi Lead nối shell.
