# I009 DONE — A2-01 (Slicer ≥5.8 API & DentalSegmentator)
- Branch: `wp/A2-01` (chưa merge `main`, chưa push). Model tier: `inherit` (Neon XHigh).
- Mức kiểm chứng: `research/source-audit` (thời gian chạy máy trạm: `CHƯA XÁC MINH trên máy trạm`).
- File mới: `docs/research/I009_slicer_api_notes.md` (không sửa code; đã dọn `/tmp/ivn_research_ds`).
- Commit kiểm toán: `gaudot/SlicerDentalSegmentator@90e1ecc7af273710da290148c9c5ebb75e4b1e7d` + `KitwareMedical/SlicerNNUnet@45557d4a6688e9802ea3ba8abba46dce91a9e430` + `Slicer/Slicer@v5.8.1` & `v5.10.0`.
- Trích dẫn đã xác minh: 20 URL (HTTP 200) + trích dẫn `repo@commit:file:dòng` trực tiếp (≥3).
- Nhãn đầu ra DentalSegmentator: `{1: Maxilla & Upper Skull, 2: Mandible, 3: Upper Teeth, 4: Lower Teeth, 5: Mandibular canal}` (không có xoang hàm); GUI lọc island `<60 mm³` cho nhãn 1–4, bỏ qua nhãn 5; bọc `SlicerNNUNetLib.SegmentationLogic`.
- Slicer Python/NumPy: `v5.8.0/v5.8.1` = Python `3.9.10` + `numpy==1.26.4`; `v5.10.0` = Python `3.12.10` + `numpy==2.0.2` (khuyến nghị 5.10.0+ trên Windows; macOS chính thức chạy Rosetta 2 `x86_64`, CPU-only).
- RAS↔LPS: `IJKToRAS` chỉ nhân trái `diag(-1,-1,1,1)` (không dùng `D@M@D`); đề xuất Lead thêm helper `IJKToRAS↔IJKToLPS` vào `ivn/frames.py`.
- Lệnh kiểm: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Output pytest dòng cuối: `85 passed in 2.42s`
TIẾP: Lead kiểm I009_slicer_api_notes.md để mở A2-02 (seg_runner).
