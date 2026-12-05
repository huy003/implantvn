# A2-05 DONE — Nghiên cứu Pano + FDI (F02)
- Branch: `wp/A2-05` · Model tier: `inherit`/Neon XHigh · Mức kiểm chứng: `research/web-verified` (chưa chạy trên ca thật/Windows).
- File đã tạo: `docs/research/A2-05_pano_fdi.md` (40 URL duy nhất đã xác minh qua web; không sửa file code hay `THIRD_PARTY.md`).
- Cảnh báo `THIRD_PARTY.md` dòng 8: `MIC-DKFZ/ToothSeg` (`b29d101`, Apache-2.0; Zenodo `14893540` CC BY 4.0; train trên ToothFairy2 CC BY-NC-SA 4.0) là **3D CBCT (~302s/ca trên RTX A6000)**, KHÔNG phải 2D pano — đề xuất Lead chuyển cột `Dùng ở` khỏi `WP-02`.
- Ứng viên 2D pano FDI hàng đầu cho V1 nội bộ (Windows x64 CPU / ONNX Runtime MIT):
  1. `DrEnosh/mouthtwin` (`mouthtwin-teeth.onnx`, MobileNetV2 U-Net ~4.2M params, mask+FDI+implant/crown/filling/RCT; weights CC BY-NC-SA 4.0; code license & mAP: `CHƯA XÁC MINH`).
  2. `ricoleehduu/Dental-Segment` (`Dataset002_ToothFDI`, 2D nnU-Net 52 lớp FDI, `checkpoint_best.pth` 374 MB + SHA256; code Apache-2.0; weights research-use only).
  3. Đối chứng nhanh (lưu ý AGPL-3.0 lan sang cả ONNX): `promitbhattacharjee/dental-panoramic-xray-segmentation` (`yolov8n-seg`, 7.04 MB, Universal 1–32 → FDI 11–48; nguồn dataset: `KHÔNG ĐỦ`).
- Đã kiểm toán license DENTEX (CC BY-NC-SA 4.0), Tufts (CC BY 4.0, đăng ký), UFBA-UESC/OdontoAI (học thuật phi thương mại), ToothFairy2 (CC BY-NC-SA 4.0), STS-2D-Tooth (CC BY 4.0, binary mask), và loại Detectron2/DentexSegAndDet (lỗi Windows / không file LICENSE).
- Đã phân tích edge case F02: mất răng R46/R16 & adjacent mislabeling (hậu xử lý đơn điệu cung hàm fail-closed), `pano_source` (`radiograph` vs `cbct_reconstruction`), triển khai Windows CPU `onnxruntime`, và human-in-the-loop qua `ivn/review.py`.
- Lệnh kiểm: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A2-05 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Kết quả pytest: `85 passed in 2.44s`
TIẾP: Lead kiểm trích dẫn A2-05_pano_fdi.md và chốt hướng implement F02
