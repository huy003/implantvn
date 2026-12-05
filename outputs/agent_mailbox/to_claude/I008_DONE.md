# I008 DONE — A3-01 Nghiên cứu port `AREG_IOSCBCT` (`SlicerAutomatedDentalTools`)
- Nhánh: `wp/A3-01` · Model: `inherit` (Neon XHigh) · Mức kiểm chứng: `research/source-audit` (0 dữ liệu bệnh nhân, 0 khối code sao chép).
- File mới tạo: `docs/research/I008_areg_ioscbct_notes.md`, `outputs/agent_mailbox/to_claude/I008_DONE.md`.
- Nguồn kiểm toán: `DCBIA-OrthoLab/SlicerAutomatedDentalTools@73af787db8e421decce2a3b1a34fa98d4569a5c5` (`73af787`, 2026-11-30) — **104 trích dẫn `file:dòng`** (102 duy nhất) + **9 URL** (đã xóa `/tmp/ivn_research_areg`).
- Khả năng port (cho A3-02/A3-03): lõi `AREG_IOSCBCT.py` **không dùng model AI / PyTorch3D / MONAI / Slicer / Conda / WSL2**; ICP point-to-plane + dual-winding (`sign=±1`) + normal filter (`0.5`) + LOO outlier trim đã viết bằng `numpy` + `scipy` (`cKDTree`, `Rotation`). Chỉ cần thay `vtkLandmarkTransform` (Kabsch SVD), pháp tuyến (thuần `numpy`), đọc CBCT (`ivn.geom.dicom_io`), và crop ROI trước Marching Cubes (16 GB RAM).
- Lỗ hổng an toàn phải vá ở contract A3-02: AREG chỉ có 1 hard gate (`MIN_ICP_FITNESS=0.05`); `drift`, `spread`, `residual`, `<3` điểm không fail-closed; thiếu TRE held-out, thiếu gate phản chiếu (`det=-1`)/scale/đơn vị/kim loại, không trả `T_total`, bỏ qua `coordinateSystem` (RAS/LPS) trong `.mrk.json`, và bắt buộc đủ 2 hàm. Mọi ngưỡng phi toán học đánh dấu `THAM_SO_MO`.
- License (`THIRD_PARTY.md`): `LICENSE` gốc là 3D Slicer v1.0 (BSD-style, research-only), mâu thuẫn với `README.md:920` ghi Apache 2.0; toàn bộ weights thượng nguồn (`ALI_CBCT` ~12.87 GB, `ALIDDM` 189 MB, `PreASO`/`Gold`/`ShapeAXI`) đều `CHƯA XÁC MINH` — `ivn/reg.py` không nên phụ thuộc chúng.
- Lệnh kiểm lại:
  `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A3-01 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest dòng cuối: `85 passed in 2.58s`
TIẾP: Carbon đọc I008_areg_ioscbct_notes.md khi viết contract A3-02 (I004); Lead kiểm
