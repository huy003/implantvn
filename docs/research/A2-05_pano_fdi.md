# A2-05 — Nghiên cứu Phát hiện Răng & Đánh số FDI trên Phim Toàn cảnh 2D (F02)

> **Work Package:** `A2-05` · **Chức năng mục tiêu:** F02 (Phân tích phim toàn cảnh / OPG: phát hiện răng, đánh số FDI 11–48, đề xuất vùng mất răng R46/R16 và răng kế cận, cho phép bác sĩ hiệu chỉnh và duyệt).
> **Cập nhật:** 05/12/2026 · **Mức kiểm chứng:** `research/web-verified` (chưa tải weights chạy benchmark thực tế trên máy trạm Windows hay ca thật).
> **Phạm vi tuân thủ:** `PROJECT_CONTEXT.md` §2 (prototype kiểm thử nội bộ dưới giám sát chuyên gia implant, **không dùng điều trị thật**, chưa thương mại hóa ở V1), `AGENTS.md` §2 (fail closed, không ngưỡng lâm sàng mặc định, không dữ liệu bệnh nhân, ghi đủ license code & weights/data vào `THIRD_PARTY.md`), `ENVIRONMENT.md` (code viết trên Mac M1, vận hành chính trên Windows x64 — cấu hình GPU/VRAM/RAM máy trạm hiện **CHƯA XÁC NHẬN**).
> **Quy ước bằng chứng:** Mọi nhận định kỹ thuật, license và liên kết tải weights đều gắn URL đã xác minh qua web. Mọi thông số chưa được nguồn chính thức công bố hoặc chưa đo thực nghiệm đều ghi rõ **`CHƯA XÁC MINH`** hoặc **`KHÔNG ĐỦ`**.

---

## 1. Tóm tắt điều hành & Phát hiện trọng yếu

1. **Phát hiện nhầm modality trong `THIRD_PARTY.md` — `MIC-DKFZ/ToothSeg` là 3D CBCT, KHÔNG PHẢI 2D Panoramic:**
   - Dòng 8 của `THIRD_PARTY.md` hiện ghi `ToothSeg (tùy chọn) | b29d101 | Apache-2.0 | CC BY 4.0, train trên ToothFairy2 | WP-02`.
   - Xác minh thực tế cho thấy **`MIC-DKFZ/ToothSeg`** là mạng **3D dual-branch nnU-Net cho ảnh cắt lớp 3D CBCT** (không nhận ảnh 2D OPG/PNG/JPG), tốn trung bình **~302,36 giây/ca (~5 phút)** ngay trên GPU máy chủ **NVIDIA RTX A6000**, và dữ liệu huấn luyện **ToothFairy2** mang license **CC BY-NC-SA 4.0** (chỉ phi thương mại) dù bản ghi weights Zenodo gắn tag CC BY 4.0.
   - **Hành động đề xuất cho Lead:** Không dùng `ToothSeg` cho F02 (2D pano). Nếu giữ `ToothSeg` như lựa chọn sau V1 cho phân đoạn từng răng trên 3D CBCT (bổ sung cho `DentalSegmentator` vốn chỉ gộp 2 lớp `Upper teeth` / `Lower teeth`), cần sửa cột `Dùng ở` trong `THIRD_PARTY.md` từ `WP-02` sang `F04/F07 tùy chọn (3D CBCT)`.
2. **Tồn tại nhiều repo học thuật pano FDI nổi tiếng nhưng KHÔNG công khai weights sẵn, hoặc vướng Windows/license:**
   - `ibrahimethemhamamci/HierarchicalDet` (baseline chính thức MICCAI 2023 DENTEX) và `xyzlancehe/DentexSegAndDet` (hạng 1 DENTEX 2023) **không** cung cấp link tải checkpoint đầy đủ; thêm nữa `HierarchicalDet` phụ thuộc **Detectron2** (Meta chính thức không hỗ trợ Windows), còn `DentexSegAndDet` **không có file LICENSE** (*All Rights Reserved*).
   - Các model YOLOv8/YOLO11 của Ultralytics (kể cả sau khi xuất sang `.onnx`) vẫn chịu ràng buộc **AGPL-3.0** theo tuyên bố bản quyền của Ultralytics nếu dùng thương mại đóng nguồn.
3. **Hai ứng viên 2D Pano FDI có weights công khai khả thi nhất cho V1 nội bộ trên Windows x64:**
   - **Ưu tiên 1 (ONNX CPU-first, nhẹ, không dính AGPL):** **`DrEnosh/mouthtwin`** (`public/models/mouthtwin-teeth.onnx`, U-Net + MobileNetV2 ~4.2M tham số, chạy trực tiếp qua `onnxruntime` MIT trên Windows CPU, xuất mask + FDI + vật liệu nha khoa gồm *implant/crown/filling/root-canal*; weights **CC BY-NC-SA 4.0** — hợp lệ cho kiểm thử nội bộ V1, cấm thương mại hóa; **cần benchmark độ chính xác thực tế vì chưa công bố mAP/F1**).
   - **Ưu tiên 2 (2D nnU-Net 52 lớp FDI, cùng họ framework với DentalSegmentator F04):** **`ricoleehduu/Dental-Segment`** (`Dataset002_ToothFDI`, `checkpoint_best.pth` 374 MB kèm `SHA256SUMS.txt`, code **Apache-2.0**, weights **research-use only**, tắt horizontal-flip để giữ đúng cực tính trái–phải FDI; tốc độ CPU Windows cần đo thực tế).
   - **Đối chứng nhanh (lưu ý AGPL-3.0 & thiếu nguồn dataset):** **`promitbhattacharjee/dental-panoramic-xray-segmentation`** (`yolov8n-seg` ~7.04 MB, công bố Box mAP@50 = 94.8% / Mask mAP@50 = 94.4% cho 32 răng hệ Universal 1–32 ánh xạ 1–1 sang FDI 11–48).
4. **Không có pretrained model công khai nào xử lý triệt để vùng mất răng R46/R16 và domain shift của pano tái tạo từ CBCT chỉ bằng suy luận mạng nơ-ron thuần túy:** F02 bắt buộc phải có **tầng hậu xử lý hình học cung răng fail-closed** + **cờ `pano_source`** + **quy trình bác sĩ hiệu chỉnh & duyệt qua `ivn/review.py`**.

---

## 2. Bảng so sánh Repo / Model Phát hiện Răng & Đánh số FDI

> **Chú thích đọc bảng:**
> - Nhóm **A** = mô hình 2D Panoramic có sẵn weights công khai cho nhiệm vụ phát hiện/phân đoạn + đánh số răng.
> - Nhóm **B** = repo tham khảo / challenge / chỉ phát hiện bệnh lý (không có weights FDI sẵn hoặc không xuất nhãn FDI).
> - Nhóm **C** = mô hình **khác modality** (3D CBCT hoặc ảnh smartphone) — đưa vào bảng để đối chiếu và **chống nhầm lẫn**.

| Repo/Model | Architecture | Task/Output (bbox / instance mask / FDI 11–48 / missing tooth / pathology) | Pretrained weights available? (exact URL) | Code license | Weights/Dataset license | CPU feasibility (Windows x64 CPU vs CUDA, size/runtime) | Source URL |
|---|---|---|---|---|---|---|---|
| **[A1] `DrEnosh/mouthtwin`** (`mouthtwin-teeth.onnx`) | U-Net với encoder **MobileNetV2** (~4.2M tham số), định dạng **ONNX** | Pixel mask từng răng + **FDI** + nhận diện vật liệu/phục hình (**implants, crowns, fillings, root-canal**); **không** có lớp missing tooth tường minh (suy ra từ FDI vắng mặt); không xuất pathology kiểu DENTEX | **CÓ** — file `public/models/mouthtwin-teeth.onnx` trong repo: https://github.com/DrEnosh/mouthtwin | **`CHƯA XÁC MINH`** (README chỉ ghi rõ license cho weights/assets; cần kiểm trực tiếp file `LICENSE` ở gốc repo trước khi tái sử dụng code JS/TS; nếu chỉ nạp `.onnx` bằng `onnxruntime` tự viết thì không dùng code repo) | **Weights: CC BY-NC-SA 4.0** (phi thương mại, share-alike). Tập train tổng hợp: DENTEX (CC BY-NC-SA 4.0), Cluj OPG (CC BY 4.0), STS-2D-Tooth (CC BY 4.0), AKU OPG, UFBA-425 | **Rất khả thi trên Windows x64 CPU** qua `onnxruntime` (MIT). ~4.2M params (chạy được cả WASM trên trình duyệt); dung lượng file `.onnx` chính xác trên đĩa & latency Python Windows CPU: **`CHƯA XÁC MINH`** | https://github.com/DrEnosh/mouthtwin |
| **[A2] `ricoleehduu/Dental-Segment`** (`Dataset002_ToothFDI`) | **2D nnU-Net** (`nnUNetTrainer_noMirror__nnUNetPlans__2d`, `fold_all`, patch `512×1024`, tắt mirroring/TTA để bảo toàn cực tính trái–phải FDI) | Semantic/instance pixel mask cho **52 lớp FDI** (32 răng vĩnh viễn 11–48 + 20 răng sữa 51–85) + nền; **không** có lớp missing tooth; **không** có pathology | **CÓ** — file `model/Dataset002_ToothFDI/nnUNetTrainer_noMirror__nnUNetPlans__2d/fold_all/checkpoint_best.pth` (kèm `SHA256SUMS.txt` & `PROVENANCE.md`) tại: https://github.com/ricoleehduu/Dental-Segment | **Apache-2.0** (kế thừa nnU-Net) | **Weights: Research-use only** theo thỏa thuận sử dụng dữ liệu cơ sở y tế (dataset ảnh gốc không công khai vì bảo mật bệnh nhân) | **Khả thi có điều kiện trên Windows x64 CPU** qua PyTorch/`nnUNetv2` (`-device cpu`). Checkpoint = **374 MB** (train trên RTX 4060 Ti). Thời gian chạy 2D CPU cụ thể: **`CHƯA XÁC MINH`** (dự kiến chậm hơn YOLO/MobileNetV2 nhưng nhẹ hơn nhiều so với 3D nnU-Net) | https://github.com/ricoleehduu/Dental-Segment |
| **[A3] `promitbhattacharjee/dental-panoramic-xray-segmentation`** | **YOLOv8 Nano Segmentation** (`yolov8n-seg`, ~3.39M tham số) | Bbox + instance pixel mask cho **32 răng vĩnh viễn** theo hệ **Universal 1–32** (ánh xạ song ánh 1–1 sang **FDI 11–48**); không có missing tooth/pathology. Công bố trên HF card: Box mAP@50 = 94.8%, Mask mAP@50 = 94.4%, Precision = 89.8%, Recall = 91.0% | **CÓ** — `best.pt` tải từ: https://huggingface.co/promitbhattacharjee/dental-panoramic-xray-segmentation (qua `hf_hub_download(..., filename="best.pt")`) | **AGPL-3.0** (`ultralytics`; copyleft mạng/phân phối) | **Weights: AGPL-3.0** (theo HF card & điều khoản Ultralytics, áp dụng cho cả `.pt` lẫn bản export `.onnx`). **Nguồn & license dataset train: `KHÔNG ĐỦ` / `CHƯA XÁC MINH`** (không công bố rõ trên model card) | **Rất khả thi trên Windows x64 CPU**. Kích thước `best.pt` = **~7.04 MB** (3.39M params); xuất ONNX được. Công bố ~12.2 ms (~80 FPS) trên GPU; runtime CPU cụ thể: **`CHƯA XÁC MINH`** | https://huggingface.co/promitbhattacharjee/dental-panoramic-xray-segmentation · https://www.ultralytics.com/license |
| **[A4] `abychkov/dental-fdi-detection`** | **Transformer-based object detector** (kiến trúc proposal + validation tách lớp, hướng tối ưu recall lâm sàng) | Bbox + confidence cho **32 răng vĩnh viễn FDI (11–48)** (chỉ người lớn 18+, không gồm răng sữa/hỗn hợp; tập trung ca có implant/kim loại); **không** có mask, không có pathology | **CÓ (cần xác minh gating/tên file `.onnx`)** — trang model card: https://huggingface.co/abychkov/dental-fdi-detection (tên file chính xác & trạng thái public/gated: **`CHƯA XÁC MINH`**) | **Proprietary — Non-Commercial Research License** (cấm dùng thương mại, cấm chẩn đoán độc lập, cấm phân phối lại/derivative works) | **Weights: Proprietary Non-Commercial Research License**. Tập train: >4.000 ảnh pano người lớn kiểm soát chất lượng (dataset không công khai) | **Rất khả thi trên Windows x64 CPU** (đóng gói ONNX, thiết kế CPU-first). Công bố trên HF card: **~300 ms trên CPU phổ thông**, **~20 ms trên GPU**. Kích thước file cụ thể: **`CHƯA XÁC MINH`** | https://huggingface.co/abychkov/dental-fdi-detection |
| **[A5] `miquic/app-odonto-fdi-yolov8s`** *(+ `app-odonto-diagnostico-yolov8s`)* | **YOLOv8s** (`ultralytics`, fine-tune từ COCO) | Bbox phát hiện & đánh số **FDI 11–48** (`app-odonto-fdi-yolov8s`); mô hình tách biệt `diagnostico` phát hiện 4 bệnh lý DENTEX (mAP@50 = 0.540 ở `imgsz=1280` trên 106 ảnh test). Không có mask, không có missing tooth | **CÓ** — https://huggingface.co/miquic/app-odonto-fdi-yolov8s (và https://huggingface.co/miquic/app-odonto-diagnostico-yolov8s — tên file/dung lượng `.pt` chính xác ở bản FDI: **`CHƯA XÁC MINH`**) | **AGPL-3.0** (`ultralytics`) | **Weights/Dataset: CC BY-NC-SA 4.0** (kế thừa từ DENTEX; tác giả ghi rõ phục vụ học tập, **chưa kiểm định lâm sàng**) | Khả thi trên Windows x64 CPU (YOLOv8s gọn, xuất ONNX được; lưu ý `imgsz=1280` chậm hơn `640`). Size/runtime CPU cụ thể: **`CHƯA XÁC MINH`** | https://huggingface.co/miquic/app-odonto-fdi-yolov8s · https://huggingface.co/miquic/app-odonto-diagnostico-yolov8s |
| **[B1] `ibrahimethemhamamci/DENTEX` & `HierarchicalDet`** *(Baseline MICCAI 2023)* | **HierarchicalDet** (dựa trên DiffusionDet + tùy biến **Detectron2**, phân cấp quadrant → enumeration → diagnosis) | Bbox phân cấp quadrant (1–4) + vị trí (1–8) → **FDI 11–48** + 4 bệnh lý (*caries, deep caries, periapical lesion, impacted*); không có mask, không có missing tooth | **KHÔNG** — README của `HierarchicalDet` và `DENTEX` không cung cấp link tải checkpoint huấn luyện sẵn (phải tự train từ DENTEX) | **MIT** (DENTEX & HierarchicalDet); dependency Detectron2 là **Apache-2.0** | **Dataset DENTEX: CC BY-NC-SA 4.0** (phi thương mại, share-alike) | **KHÔNG khuyến nghị cho Windows x64 CPU**: Detectron2 **không được Meta hỗ trợ chính thức trên Windows** (hay lỗi build C++ extension) và DiffusionDet nặng trên CPU. Size/runtime: **`CHƯA XÁC MINH`** | https://github.com/ibrahimethemhamamci/DENTEX · https://github.com/ibrahimethemhamamci/HierarchicalDet · https://arxiv.org/abs/2305.19112 · https://arxiv.org/abs/2303.06500 · https://detectron2.readthedocs.io/en/latest/tutorials/install.html |
| **[B2] `xyzlancehe/DentexSegAndDet`** *(Hạng 1 MICCAI 2023 DENTEX — đội `sjtu-seiee-426`)* | Ensemble 3 giai đoạn: **DINO (Swin / ResNet-50)** + **YOLOv8** + **DiffusionDet** + **U-Net / SE-UNet** + **WBF** | Bbox + mask phụ trợ + **FDI 11–48** + 4 bệnh lý DENTEX | **KHÔNG** — chỉ hướng dẫn tải backbone gốc (COCO/ImageNet) và tự train qua `command_snippets.sh` | **KHÔNG CÓ FILE LICENSE** (mặc định *All Rights Reserved* — **cấm dùng lại code khi chưa xin phép**) | Huấn luyện trên **DENTEX (CC BY-NC-SA 4.0)** | **Kém trên CPU** (pipeline ensemble đa mô hình nặng phục vụ chấm điểm challenge trên GPU). Size/runtime: **`CHƯA XÁC MINH`** | https://github.com/xyzlancehe/DentexSegAndDet · https://arxiv.org/abs/2308.14161 |
| **[B3] `prabhursingh/panoramic-dental-charting`** | **PyTorch Faster R-CNN** (`torchvision`) + **HiResCAM** kiểm tra hợp lý giải phẫu; hỗ trợ horizontal flip kèm hoán đổi nhãn FDI đối xứng | Bbox + **FDI 11–48** + gán bệnh lý DENTEX theo chồng lấn bbox | **KHÔNG host sẵn** (cung cấp notebook Colab tự train trên DENTEX) | **MIT** | Dữ liệu & ảnh minh họa dựa trên **DENTEX (CC BY-NC-SA 4.0)** | Khả thi trên Windows x64 CPU nếu tự train và xuất ONNX (dùng `torchvision` thuần, tránh được Detectron2). Size/runtime: **`CHƯA XÁC MINH`** | https://github.com/prabhursingh/panoramic-dental-charting |
| **[B4] `JinweiZhu/ToothDetectionAndNumbering`** | **Detectron2 Mask R-CNN** | Bbox + instance mask + đánh số răng trên Tufts Dental Database | **KHÔNG có weights dental sẵn** (train từ Detectron2 model zoo) | **MIT** | Dùng **Tufts Dental Database** (công bố **CC BY 4.0**, yêu cầu đăng ký/chấp thuận truy cập tại Tufts) | **Kém trên Windows x64** do phụ thuộc Detectron2. Size/runtime: **`CHƯA XÁC MINH`** | https://github.com/JinweiZhu/ToothDetectionAndNumbering · http://tdd.ece.tufts.edu/ |
| **[B5] `BurakKocDev/DentXplain`** | Pipeline phân cấp ràng buộc giải phẫu (`quadrant → tooth → FDI → diagnosis`, config YOLO `dentex_b0/b1.yaml`), backend FastAPI + hàng đợi review | Bbox + **FDI 11–48** + bệnh lý DENTEX + cờ review độ tự tin thấp | **KHÔNG** (repo nêu rõ không phân phối weights hay dữ liệu DENTEX) | **MIT** (tách riêng dữ liệu phi thương mại) | Dùng **DENTEX (CC BY-NC-SA 4.0)** | **`CHƯA XÁC MINH`** (giá trị chính là tham khảo thiết kế pipeline ràng buộc giải phẫu & tách điểm tự tin review) | https://github.com/BurakKocDev/DentXplain |
| **[B6] `liodon-ai/dental-panoramic-detector`** *(Chỉ bệnh lý — loại trừ cho FDI)* | **YOLO11-Nano** (`yolo11n`, ~2.6M tham số) | **CHỈ 3 lớp bệnh lý** (`caries`, `periapical_lesion`, `impacted_tooth`) — **KHÔNG đánh số FDI, KHÔNG detect 32 răng** | **CÓ** — `best.pt` (5.2 MB) & `best.onnx` (10.1 MB) tại: https://huggingface.co/liodon-ai/dental-panoramic-detector | **AGPL-3.0** (`ultralytics`) | **Weights: CC BY-NC 4.0** (train trên DENTEX + OralXrays) | Rất nhẹ trên Windows CPU (`best.onnx` = **10.1 MB**), nhưng **không giải quyết bài toán FDI của F02**. Runtime CPU: **`CHƯA XÁC MINH`** | https://huggingface.co/liodon-ai/dental-panoramic-detector |
| **[B7] `simurgailab/tooth-detection-and-numbering-in-panoramic-radiographs`** & **`tunisch/tooth-detection-and-numbering`** | `simurgailab`: **Mask R-CNN** (ResNet-50/101) + heuristic FDI; `tunisch`: **YOLOv5** | Bbox (+ mask ở `simurgailab`) + đánh số răng FDI trên pano người lớn | `simurgailab`: **KHÔNG** (không có file weights hay Releases); `tunisch`: **`CHƯA XÁC MINH`** (không xác nhận có sẵn `.pt` dental custom trong git/Releases) | `simurgailab`: **KHÔNG CÓ LICENSE** (*All Rights Reserved*); `tunisch`: **AGPL-3.0** | **`KHÔNG ĐỦ` / `CHƯA XÁC MINH`** (dataset gốc không công khai) | **`CHƯA XÁC MINH`** — không nên chọn cho V1 do thiếu weights xác nhận & rào cản license | https://github.com/simurgailab/tooth-detection-and-numbering-in-panoramic-radiographs · https://github.com/tunisch/tooth-detection-and-numbering |
| **[C1] `MIC-DKFZ/ToothSeg`** *(commit `b29d101`, đang nằm trong `THIRD_PARTY.md`)* | **3D Dual-branch nnU-Net** (nhánh instance 0.2 mm patch `192³`/`256³` + nhánh semantic + self-correction). **CHỈ 3D CBCT — KHÔNG PHẢI 2D PANO** | Phân đoạn instance 3D từng răng + đánh số **FDI trên volume 3D CBCT** (không nhận ảnh 2D OPG) | **CÓ** — Zenodo record `14893540` (DOI `10.5281/zenodo.14893540`): https://zenodo.org/records/14893540 | **Apache-2.0** (commit `b29d101` thêm file LICENSE) | **Zenodo weights: CC BY 4.0**, **NHƯNG dataset train ToothFairy2 là CC BY-NC-SA 4.0** → chỉ nên dùng nghiên cứu nội bộ (xem §3 & §4) | **KHÔNG KHẢ THI cho F02 & rất nặng trên CPU**: trung bình **~302.36 giây/ca (~5 phút)** trên GPU **NVIDIA RTX A6000**; runtime CPU Windows: **`CHƯA XÁC MINH`** (không thực tế) | https://github.com/MIC-DKFZ/ToothSeg · https://zenodo.org/records/14893540 · https://toothfairy2.grand-challenge.org/ |

> **Cảnh báo bẫy modality phụ:** Repo `h4ppy0wl/teeth_localization_and_numbering` (TLNM, https://github.com/h4ppy0wl/teeth_localization_and_numbering, https://arxiv.org/abs/2608.06275) cung cấp sẵn weights Mask R-CNN + Docker FastAPI, nhưng được huấn luyện trên **ảnh chụp điện thoại (smartphone RGB)**, hoàn toàn không dùng được cho phim X-quang toàn cảnh (OPG).

---

## 3. Kiểm toán License các Dataset Gốc & Rủi ro Kế thừa Bản quyền

Theo `AGENTS.md` §2 luật 9, bắt buộc tách riêng **Code license** khỏi **Weights/Dataset license** trong `THIRD_PARTY.md`. Nhiều lỗi pháp lý phổ biến xuất phát từ việc trộn lẫn hai lớp này (ví dụ code MIT nhưng weights train trên dataset `CC BY-NC-SA 4.0`, hoặc chuyển `best.pt` của Ultralytics sang `.onnx` tưởng là hết AGPL).

| Dataset | Modality | Quy mô & Nhãn | License chính thức | Lưu ý truy cập & kế thừa bản quyền | Source URL |
|---|---|---|---|---|---|
| **DENTEX** (MICCAI 2023) | **2D Panoramic OPG** | Phân cấp 3 tập: quadrant, quadrant+enumeration (FDI 11–48), quadrant+enumeration+4 bệnh lý | **CC BY-NC-SA 4.0** (code repo: **MIT**) | **Non-Commercial + ShareAlike.** Mọi weights train trên DENTEX (như `mouthtwin-teeth.onnx`, `app-odonto-*`) chỉ được dùng **phi thương mại / nghiên cứu nội bộ** | https://github.com/ibrahimethemhamamci/DENTEX · https://huggingface.co/datasets/ibrahimhamamci/DENTEX · https://dentex.grand-challenge.org/ |
| **Tufts Dental Database (TDD)** | **2D Panoramic OPG** | 1.000 ảnh OPG + nhãn răng, bất thường, eye-tracking/think-aloud | **CC BY 4.0** (theo bài báo IEEE JBHI 2022 & metadata gốc) | Truy cập dữ liệu gốc qua **cổng đăng ký/chấp thuận có kiểm soát** tại Tufts (`tdd.ece.tufts.edu`). Các bản mirror bên thứ ba đôi khi gán license khác (vd CC BY-NC-SA) → bắt buộc kiểm trực tiếp Data Use Agreement từ Tufts trước khi dùng ngoài nghiên cứu | http://tdd.ece.tufts.edu/ |
| **UFBA-UESC / OdontoAI ($O^2PR$)** | **2D Panoramic OPG** | 4.000 ảnh OPG (2.000 nhãn mở / 2.000 đánh giá trên nền tảng OdontoAI), instance mask **52 lớp FDI** (32 vĩnh viễn + 20 sữa) | **Nghiên cứu học thuật phi thương mại** (đăng ký theo điều khoản dữ liệu y tế & phê duyệt đạo đức CONEP/CEP) | Bản kế thừa hợp nhất của UFBA-UESC / DNS v1–v2. Các tập con phái sinh (như UFBA-425 trên Roboflow) đôi khi ghi MIT/Apache nhưng quyền thương mại đối với ảnh gốc **`CHƯA XÁC MINH`** | https://github.com/IvisionLab/OdontoAI-Open-Panoramic-Radiographs · https://odontoai.com/dataset/ |
| **ToothFairy2** (MICCAI 2024) | **3D CBCT** *(KHÔNG phải 2D Pano)* | Volume CBCT 3D đa cấu trúc vùng hàm mặt & nhãn từng răng FDI | **CC BY-NC-SA 4.0** (theo trang chính thức Grand Challenge) | Lưu ý mâu thuẫn thứ cấp: một số repo bên thứ ba ghi nhầm CC BY-SA 4.0, nhưng trang chính thức Grand Challenge ghi **CC BY-NC-SA 4.0**. Weights `MIC-DKFZ/ToothSeg` trên Zenodo gắn CC BY 4.0 nhưng train trên ToothFairy2 → chỉ dùng **nghiên cứu nội bộ** | https://toothfairy2.grand-challenge.org/ · https://zenodo.org/records/14893540 |
| **STS-2D-Tooth** (*Scientific Data* 2025) | **2D Panoramic OPG** | 4.000 ảnh (3.500 người lớn + 500 trẻ em; 900 ảnh có mask) | **CC BY 4.0** | **Chỉ là binary tooth mask** (không có nhãn từng răng FDI 11–48). Hữu ích để pretrain/đánh giá biên răng nhưng chưa đủ tự gán FDI | https://huggingface.co/datasets/MedOtter/STS-2D-Tooth |
| **TL-pano** (Zenodo `15038971`) | **2D Panoramic OPG** | Instance segmentation lớp răng, xương ổ răng + FDI | **CC BY-NC-SA 2.0** | Ghi rõ *"for non-commercial research purposes only"* | https://zenodo.org/records/15038971 |
| **Children's Dental Panoramic Radiographs** | **2D Panoramic OPG** | Phim toàn cảnh trẻ em (răng sữa / hỗn hợp) | **CC0 1.0 (Public Domain)** | Sạch bản quyền nhất nhưng **sai nhóm tuổi đích** của ImplantVN V1 (cấy ghép implant người lớn R46/R16) | https://doi.org/10.6084/m9.figshare.c.6317013 |

### Lưu ý pháp lý bắt buộc về Ultralytics (YOLOv8 / YOLO11) & ONNX
- Theo trang bản quyền chính thức của Ultralytics (https://www.ultralytics.com/license), giấy phép **AGPL-3.0** áp dụng không chỉ cho mã nguồn Python mà còn cho **kiến trúc và toàn bộ weights huấn luyện/fine-tune (`best.pt`) lẫn file xuất sang định dạng khác (`.onnx`, TensorRT...)** khi triển khai phần mềm thương mại đóng nguồn hoặc dịch vụ mạng không mở mã nguồn (trừ khi mua Ultralytics Enterprise License).
- Với phạm vi **V1 kiểm thử nội bộ không thương mại** (`PROJECT_CONTEXT.md` §2), việc thử nghiệm nội bộ là hợp lệ, nhưng **không nên khóa chặt kiến trúc dài hạn của ImplantVN vào Ultralytics** nếu sau V1 dự án hướng tới phần mềm đóng nguồn thương mại.

---

## 4. Làm rõ vai trò `MIC-DKFZ/ToothSeg` vs `DentalSegmentator` vs F02

| Thành phần | Modality đầu vào | Nhãn đầu ra | Thời gian / Tài nguyên | Vai trò đúng trong ImplantVN |
|---|---|---|---|---|
| **DentalSegmentator** (`gaudot/SlicerDentalSegmentator`, Zenodo `10829674`) | **3D CBCT** | 5 lớp gộp: `Upper skull/Maxilla`, `Mandible`, `Upper teeth` (gộp), `Lower teeth` (gộp), `Mandibular canal` | Xem A2-01 (`I009`) | **F04 (Segmentation nền V1)** — không tách riêng FDI từng răng |
| **ToothSeg** (`MIC-DKFZ/ToothSeg`, commit `b29d101`, Zenodo `14893540`) | **3D CBCT** | Instance 3D từng răng + **FDI** | **~302.36 s/ca** trên RTX A6000 (nhánh instance 0.2 mm) | **KHÔNG dùng cho F02 (2D Pano).** Chỉ cân nhắc là tùy chọn sau V1 cho F04/F07 nếu cần tách từng răng 3D trên CBCT khi máy trạm có GPU lớn |
| **F02 Pano + FDI** *(WP này)* | **2D Panoramic** (`radiograph` hoặc `cbct_reconstruction`) | Bbox/mask 2D từng răng + **FDI 11–48** + `missing_site_candidates` + răng kế cận | Nhẹ, chạy **Windows x64 CPU** (ưu tiên ONNX Runtime) | **F02 (Khảo sát cung răng & xác nhận vị trí mất răng R46/R16 + răng kế cận R45/R47, R15/R17)** |

---

## 5. Phân tích Trường hợp Biên Lâm sàng & Kỹ thuật cho F02

### 5.1. Răng mất (Edentulous site R46 / R16) & Lỗi dịch nhãn răng kế cận

Đây là **rủi ro lâm sàng số 1 của F02** trên hai ca đại diện R46 và R16:
- **Cơ chế sai lệch của mạng học sâu:** Hầu hết model 2D pano FDI phân loại từng răng theo đặc trưng cục bộ và không có lớp `missing_tooth` tường minh. Khi bệnh nhân mất R46 lâu ngày (rất phổ biến), **R47 thường nghiêng gần (mesial tipping)** và R45 có thể di xa, làm thu hẹp khoảng mất răng; hoặc khi mất nhiều răng cối liên tiếp, mô hình dễ:
  1. Gán nhầm **R47 thành R46** (hoặc R17 thành R16), khiến thuật toán báo "mất R47" thay vì "mất R46" (**adjacent mislabeling**).
  2. Gây lỗi **trượt chỉ số hàng loạt (cascading off-by-one shift)** dọc cả cung phần tư nếu đếm tuần tự từ đường giữa mà bỏ sót 1 răng cửa/răng nanh hoặc không nhận diện được khoảng trống.
  3. Gắn nhầm nhãn răng thật lên **cầu răng (pontic)**, **implant cũ**, **chân răng còn sót (retained root)**, hoặc nhiễu do **răng khôn mọc ngầm / thiếu bẩm sinh (18/28/38/48)**, răng xoay, răng chen chúc (đã cảnh báo trong `docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md` §4.1).
- **Thiết kế tầng hậu xử lý giải phẫu bắt buộc (deterministic + fail-closed):**
  1. **Chiếu cung răng & Kiểm đơn điệu FDI (Arch Projection & Monotonicity):** Chiếu tâm bbox/mask từng răng lên đường cong cung hàm trên (Q1: `18→11`, Q2: `21→28`) và hàm dưới (Q4: `48→41`, Q3: `31→38`). Mọi vi phạm thứ tự đơn điệu (vd `45 → 47 → 46`) hoặc **nhãn FDI trùng lặp** (hai bbox cùng nhận `46`) phải lập tức sinh cờ cảnh báo `anatomy_order_violation` / `duplicate_fdi`, **tuyệt đối không tự ý ghi đè âm thầm rồi coi là chắc chắn**.
  2. **Suy luận `missing_site_candidates` bằng hai điều kiện kết hợp:** Không chỉ lấy danh sách `set(FDI_32) - detected_fdi` (sẽ báo nhầm mọi ca thiếu răng khôn 18/28/38/48 hay thiếu răng thứ 2 ở rìa phim). Chỉ đề xuất ứng viên mất răng ở vùng **R11–R17, R21–R27, R31–R37, R41–R47** (răng khôn 18/28/38/48 đưa vào nhóm `third_molar_absent_info`, không mặc định là chỉ định implant) và **kiểm chéo khoảng trống hình học** giữa hai răng kế cận (vd khoảng cách tâm/biên giữa R45 và R47 so với bề rộng trung vị răng cối nhỏ/lớn kế cận).
  3. **Không hardcode ngưỡng lâm sàng mặc định (`AGENTS.md` §2 luật 6):** Tỷ lệ khoảng trống tối thiểu để gợi ý khoảng mất răng, ngưỡng confidence cảnh báo (`low_conf_threshold`), ngưỡng NMS IoU phải là tham số config đọc từ file cấu hình có người duyệt (`THAM_SO_MO` cho tới khi bác sĩ/Lead chốt).
  4. **Tín hiệu phục hình sẵn có:** Nếu dùng `mouthtwin-teeth.onnx` (có kênh nhận diện `implant/crown/filling/RCT`), gắn cờ `existing_restoration_or_implant` tại từng vùng để bác sĩ nhận ra ngay răng trụ cầu hoặc implant cũ, tránh nhầm pontic là răng tự nhiên.
  5. **Fail closed (`AGENTS.md` §2 luật 5):** Khi ảnh hỏng, số răng detect quá thấp (vd mất răng toàn hàm/hầu hết hàm không xác định nổi đường giữa), hoặc xung đột nhãn tại vùng quan tâm → trả `site_fdi: null`, `status: "needs_manual_selection"`, kèm lý do rõ ràng; **không bao giờ tự bịa `46`/`16` hay trả confidence giả**.

### 5.2. Phân biệt Phim Pano Thật (`radiograph`) vs Pano Tái tạo từ CBCT (`cbct_reconstruction`)

Trong `ivn/case_store.py` (dòng 25, 221–225), hợp đồng hồ sơ ca đã khóa cứng:
```python
PANO_SOURCES = ("radiograph", "cbct_reconstruction")
```
và từ chối đăng ký `kind="pano"` nếu thiếu `pano_source`. F02 phải tận dụng trực tiếp trường này vì hai nguồn có **domain shift** vật lý rất lớn:

| Khía cạnh | `radiograph` (Phim OPG thật) | `cbct_reconstruction` (Pano cong MPR/MIP/RaySum từ CBCT) |
|---|---|---|
| **Vật lý tạo ảnh** | Quét tia X quay thực tế quanh đầu bệnh nhân | Tái chiếu số từ volume voxel 3D theo đường cong cung hàm |
| **Đặc trưng hình ảnh & xảo ảnh** | Phóng đại không đều theo vùng, bóng ma cột sống/ngành lên xương hàm dưới, **chồng lấp cung gò má ở vùng R16**, độ mờ ngoài rãnh tiêu cự (focal trough) | Tương phản sắc nét hơn, ít bóng ma cột sống, nhưng có xảo ảnh vệt kim loại kiểu CBCT, bậc thang lát cắt, nhạy cảm với độ dày lát (slab thickness) và cách vẽ đường cong |
| **Trường nhìn (FOV)** | Luôn đủ toàn cung 2 hàm (trừ phim bị cắt lỗi) | **Thường bị cắt cụt FOV** (CBCT khu trú chỉ chụp 1/4 hoặc 1/2 cung hàm → mất đường giữa & răng đối bên → model pano toàn hàm rất dễ sụp đổ đánh số FDI!) |
| **Tương thích với pretrained OPG** | Cùng miền với DENTEX / Tufts / UFBA-UESC / STS-2D | **Có domain shift** — độ tin cậy cấp ca giảm đáng kể nếu không hiệu chuẩn hoặc kiểm soát FOV |

- **Quy định bắt buộc cho module F02:**
  1. Đọc `pano_source` từ `raw/manifest.json` (fail closed nếu thiếu hoặc không nằm trong `PANO_SOURCES`).
  2. Khi `pano_source == "cbct_reconstruction"`: tự động gắn cờ `domain_shift_warning = "cbct_reconstruction"` vào output JSON và UI; nếu khung hình có tỷ lệ khung/vùng răng bất thường (nghi FOV khu trú không đủ 2 bên đường giữa), bật cờ `partial_fov_suspected` và yêu cầu bác sĩ xác nhận tay toàn bộ nhãn FDI thay vì tin tự động.
  3. **Cấm dùng pano đo hình học xương implant:** Dù là `radiograph` hay `cbct_reconstruction`, F02 **tuyệt đối không xuất** độ rộng xương ngoài–trong (buccolingual width), khoảng cách mm tới ống thần kinh răng dưới hay đáy xoang. Mọi số đo vật lý mm chỉ được tính từ CBCT trong hệ `CBCT_LPS` (`ivn/geom/geometry.py`).

### 5.3. Lộ trình Triển khai Windows x64 CPU / ONNX Runtime (`ENVIRONMENT.md`)

- **Thực tế hạ tầng (`ENVIRONMENT.md` §1–§2):** Code phát triển trên macOS ARM64 (M1 16 GB), nhưng máy vận hành thật là **Windows x64 ở phòng khám**, hiện **chưa có `workstation_report.json`** (chưa biết có GPU NVIDIA/CUDA hay chỉ chạy CPU, chưa biết chính xác phiên bản Python và `numpy` đi kèm 3D Slicer).
- **Lý do chọn `onnxruntime` (MIT) làm đường inference chuẩn cho F02:**
  1. **Hỗ trợ Windows x64 hạng nhất:** `pip install onnxruntime` cài wheel binary chính thức trên Windows 10/11 x64 (chỉ cần Microsoft Visual C++ 2019+ Redistributable; nguồn: https://onnxruntime.ai/, https://pypi.org/project/onnxruntime/, https://github.com/microsoft/onnxruntime). Không cần biên dịch C++ hay CUDA toolkit như Detectron2 (https://detectron2.readthedocs.io/en/latest/tutorials/install.html).
  2. **Tách lớp `device` theo config (`ENVIRONMENT.md` §2 luật 4):** Execution provider chọn động theo config: `CPUExecutionProvider` (mặc định an toàn cho mọi máy Windows/Mac), tùy chọn `CUDAExecutionProvider` (`onnxruntime-gpu`) nếu `workstation_report.json` xác nhận có CUDA tương thích; **không** phụ thuộc Metal/MPS.
  3. **Tránh xung đột Python / `numpy` trong 3D Slicer (`ENVIRONMENT.md` §2 luật 5):** Toàn bộ code F02 nằm trong package `ivn/` dùng `pathlib.Path` + `encoding="utf-8"`, không import `Slicer` trong logic inference. Vỏ Slicer (`slicer/ImplantVN`) gọi module F02 qua **worker subprocess dùng venv riêng** (hoặc trực tiếp nếu `workstation_report.json` xác nhận Python/numpy của Slicer tương thích `onnxruntime`) để tuyệt đối không cài đè `numpy` của Slicer.
  4. **Quản lý file weights an toàn:** Không commit file weights lớn vào git; tải một lần vào cache cục bộ trên máy trạm (hỗ trợ chế độ **offline** tại phòng khám sau khi đã tải sẵn), kiểm **SHA-256** trước khi nạp (fail closed nếu hash lệch).

### 5.4. Quy trình Bác sĩ Hiệu chỉnh (Human-in-the-Loop Editable FDI) & Tích hợp `ivn/review.py`

F02 là bước chốt đầu vào định danh vị trí cấy ghép (`site_fdi`, ví dụ `46` hoặc `16`) cho toàn bộ chuỗi hạ nguồn (F05 đo xương tại vị trí đó, F08 mão ảo, F09 planner, F12 Decision Engine, F14 báo cáo PDF). Do đó quy trình hiệu chỉnh phải gắn chặt với `ivn/review.py`:

```text
[Pano 2D + pano_source]
        │
        ▼ (AI inference + hậu xử lý cung răng fail-closed)
[Artifact "f02_pano_fdi" · state = draft_ai]
   • detections: [{id, bbox_px, polygon_px?, fdi_pred, conf, flags}]
   • missing_site_candidates: [{fdi, gap_bbox_px, adjacent_fdi: [45, 47], conf, flags}]
   • provenance: {pano_source, pano_sha256, model_id, model_sha256, device}
        │
        ├── Bác sĩ giữ nguyên đề xuất ───────────────────────────┐
        │                                                        ▼
        └── Bác sĩ sửa (đổi FDI / thêm-xóa răng / chọn R46,R16)  │
                  │  ReviewGraph.transition(..., "edited_by_clinician", by=clinician_id)
                  ▼  (lưu audit diff: ai_value vs clinician_value + reason_code)
            [state = edited_by_clinician] ──► [under_review] ──► [approved (by=clinician_id)]
                                                                       │
        (Nếu bác sĩ sửa lại FDI sau khi đã lập kế hoạch)               │
        ReviewGraph.new_version("f02_pano_fdi", by=clinician_id) ──────┴──► tự động "superseded"
        mọi artifact downstream (F05, F08, F09, F12, F14) → chặn render báo cáo cũ!
```

- **Các thao tác sửa tối thiểu bác sĩ phải làm được trên UI F02:**
  1. **Sửa nhãn FDI** của bất kỳ bbox/mask nào (chọn từ bảng FDI chuẩn 11–48 / 51–85 hoặc gắn cờ `implant_existing` / `pontic` / `retained_root`).
  2. **Thêm / xóa hộp răng** (bù false negative hoặc xóa false positive lên cầu răng/xương).
  3. **Xác nhận tường minh `target_site_fdi`** (ví dụ `46` hoặc `16`) và **cặp răng kế cận** (`adjacent_mesial_fdi`, `adjacent_distal_fdi`, có thể `null` nếu mất răng tận cùng/free-end saddle).
  4. **Hiển thị trực quan nguồn sửa (`PROJECT_CONTEXT.md` §2):** Gắn huy hiệu rõ ràng phân biệt nhãn do AI sinh (`draft_ai`) và nhãn đã được bác sĩ chỉnh (`edited_by_clinician`), cùng bảng nhật ký chỉnh sửa (phục vụ lưu `ivn/knowledge/` về sau).
  5. **Khóa quyền duyệt (`AGENTS.md` §2 luật 7):** `ivn/review.py` đã chặn `by == "ai"` hoặc `by.startswith("agent")` chuyển trạng thái `approved`; báo cáo F14 chỉ `can_render()` khi `f02_pano_fdi` (nếu ca có bước pano) và toàn bộ chuỗi upstream ở trạng thái `approved`.

---

## 6. Khuyến nghị Triển khai V1 & Ghi chú `THIRD_PARTY.md`

### 6.1. Chiến lược Kiến trúc F02 cho Demo V1

1. **Thiết kế giao diện module tách backend (`ivn/pano_fdi.py`, WP triển khai sau khi Lead duyệt):**
   - Tách riêng 3 lớp:
     1. **Adapter model (`PanoFdiBackend`)**: nạp model theo config (`backend`, `weights_path`, `weights_sha256`, `device`).
     2. **Hậu xử lý giải phẫu cung răng (`ivn/pano_postprocess.py`, tự viết, hoàn toàn deterministic, có unit test synthetic)**: kiểm đơn điệu cung hàm, phát hiện trùng FDI, suy luận `missing_site_candidates` kèm răng kế cận, loại trừ mặc định răng khôn 18/28/38/48 khỏi gợi ý mất răng, xử lý cờ `pano_source` và fail-closed.
     3. **Bản ghi duyệt & hiệu chỉnh**: xuất JSON chuẩn tương thích schema A9-02 và nối `ivn/review.py`.
2. **Thứ tự lựa chọn Pretrained Model cho V1 (phạm vi kiểm thử nội bộ dưới giám sát chuyên gia):**
   - **Lựa chọn chính đề xuất thử nghiệm trước: `DrEnosh/mouthtwin` (`public/models/mouthtwin-teeth.onnx`)**
     - *Ưu điểm:* Sẵn file `.onnx` nhẹ (~4.2M params, MobileNetV2 U-Net), chạy trực tiếp bằng `onnxruntime` (MIT) trên Windows x64 CPU và Mac M1 mà **không cần PyTorch nặng, không cần Detectron2, không dính AGPL-3.0**; ngoài mask + FDI còn phát hiện **implant / crown / filling / root-canal** (rất hữu ích cho cảnh báo ca phục hình sẵn).
     - *Điều kiện mở khóa trước khi code tích hợp cứng:* Cần một bước kiểm chứng kỹ thuật ngắn (trên ảnh public như DENTEX/Tufts hoặc ảnh ẩn danh nội bộ tại phòng khám) để (a) xác nhận cấu trúc tensor vào/ra thực tế của `mouthtwin-teeth.onnx`, (b) kiểm tra file `LICENSE` ở gốc repo `DrEnosh/mouthtwin`, và (c) đo độ chính xác FDI + độ trễ CPU Windows thật (vì repo chưa công bố mAP/F1 — **`CHƯA XÁC MINH`**).
   - **Lựa chọn dự phòng #1 (nếu `mouthtwin-teeth.onnx` không đạt độ chính xác FDI kỳ vọng): `ricoleehduu/Dental-Segment` (`Dataset002_ToothFDI`)**
     - *Ưu điểm:* 2D nnU-Net (Apache-2.0, dùng chung stack `nnU-Net v2` đã có sẵn từ DentalSegmentator F04), hỗ trợ tới **52 lớp FDI**, tắt mirroring đúng chuẩn nha khoa, có sẵn `checkpoint_best.pth` (374 MB) + `SHA256SUMS.txt` + `PROVENANCE.md`.
     - *Đánh đổi:* Weights **research-use only**, nặng hơn trên CPU (cần đo thời gian chạy CPU thực tế trước khi chốt).
   - **Lựa chọn đối chứng tham khảo (không khuyến nghị khóa cứng): `promitbhattacharjee/dental-panoramic-xray-segmentation`**
     - Chỉ dùng làm mốc so sánh nhanh trên Colab/test nội bộ vì **vướng AGPL-3.0 (Ultralytics)** và **không công khai dataset nguồn (`KHÔNG ĐỦ`)**; phải viết bảng ánh xạ kiểm thử 1–1 Universal 1–32 ↔ FDI 11–48.
   - **Trường hợp tối giản an toàn (Fallback khi máy trạm không có OPG chuẩn hoặc model chưa đạt ngưỡng):** Vì `PROJECT_CONTEXT.md` & `ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md` cho phép pano là nguồn tùy chọn và luôn có bác sĩ xác nhận, giao diện F02 cần cho phép chế độ **manual-first / clinician-confirmed** (bác sĩ chọn trực tiếp `site_fdi` R46/R16 trên ảnh pano hoặc từ sơ đồ răng nếu AI trả `uncertain`), không làm tắc đường găng hình học CBCT F04–F14.
3. **Lộ trình hậu-V1 (nếu dự án thương mại hóa đóng nguồn — loại bỏ hoàn toàn NC & AGPL):**
   - Tự huấn luyện detector/segmenter bằng framework **permissive** (**RF-DETR** Apache-2.0 — https://github.com/roboflow/rf-detr, hoặc **Torchvision Faster/Mask R-CNN** BSD-3-Clause, hoặc **nnU-Net v2 2D** Apache-2.0 — https://github.com/MIC-DKFZ/nnUNet) và xuất sang **ONNX Runtime** (MIT).
   - Dữ liệu huấn luyện phải sạch điều khoản `NC-SA`: dùng dữ liệu phòng khám có bản đồng ý hợp lệ + dữ liệu mở cho phép sử dụng rộng rãi sau khi kiểm tra điều khoản trực tiếp (vd **STS-2D-Tooth** CC BY 4.0 để pretrain biên răng, và kiểm tra Data Use Agreement trực tiếp của **Tufts Dental Database** CC BY 4.0); **tuyệt đối không trộn DENTEX / ToothFairy2 / TL-pano** vào bộ train thương mại.

### 6.2. Đề xuất cập nhật `THIRD_PARTY.md` (chỉ đề xuất cho Lead — A2-05 không sửa `THIRD_PARTY.md`)

1. **Sửa dòng 8 hiện có (`ToothSeg`):**
   - Hiện tại: `| ToothSeg (tùy chọn) | b29d101 | Apache-2.0 | CC BY 4.0, train trên ToothFairy2 | WP-02 | chỉ nghiên cứu nội bộ |`
   - Đề xuất sửa: `| ToothSeg (tùy chọn, 3D CBCT) | b29d101 | Apache-2.0 | Zenodo 14893540: CC BY 4.0; dataset ToothFairy2: CC BY-NC-SA 4.0 | F04/F07 (sau V1, KHÔNG dùng cho F02 2D pano) | 3D CBCT (~5 phút/ca trên RTX A6000); chỉ nghiên cứu nội bộ |`
2. **Bổ sung khi chốt implement F02 (chỉ thêm đúng thành phần thật sự cài/tải):**
   - `onnxruntime` | `<version>` | MIT | — | `ivn.pano_fdi` (F02) | CPU-first trên Windows x64 & macOS
   - *(Nếu chọn A1)* `DrEnosh/mouthtwin` (`mouthtwin-teeth.onnx`) | `<commit + sha256>` | `CHƯA XÁC MINH` (không dùng code JS nếu chỉ nạp ONNX) | **CC BY-NC-SA 4.0** (train trên DENTEX + Cluj + STS-2D + AKU + UFBA-425) | F02 (nghiên cứu nội bộ V1) | cấm thương mại hóa
   - *(Nếu chọn A2)* `ricoleehduu/Dental-Segment` (`Dataset002_ToothFDI`) | `<commit + sha256>` | Apache-2.0 | **Research-use only** (institutional DUA, dataset không công khai) | F02 (nghiên cứu nội bộ V1) | 2D nnU-Net, 52 lớp FDI, 374 MB

### 6.3. Danh sách Thông tin còn thiếu (`CHƯA XÁC MINH` / `KHÔNG ĐỦ`) cần giải quyết trước khi code F02

| Hạng mục | Trạng thái | Tác động | Ai xử lý |
|---|---|---|---|
| Cấu hình máy trạm phòng khám (`workstation_report.json`: GPU/VRAM/RAM, Slicer Python & numpy) | `CHƯA XÁC MINH` | Quyết định có dùng được CUDA/nnU-Net 2D hay bắt buộc ONNX CPU | Huy (`A10-04`) |
| Phòng khám có phim OPG thật (`radiograph`) đồng bộ cho ca R46/R16 hay chỉ có `cbct_reconstruction` | `CHƯA XÁC MINH` | Nếu chỉ có CBCT khu trú (FOV hẹp), mô hình pano toàn cung sẽ bị giảm mạnh độ chính xác | Huy + Bác sĩ phòng khám |
| Độ chính xác FDI & tốc độ CPU Windows thật của `mouthtwin-teeth.onnx` và `ricoleehduu/Dental-Segment` (nhất là ca mất R46/R16) | `CHƯA XÁC MINH` | Cần chạy smoke benchmark trên tập public (DENTEX/Tufts) hoặc synthetic/Colab trước khi chốt backend mặc định | Neon / Carbon (WP kế tiếp sau A2-05) |
| Kiểm tra file `LICENSE` code của `DrEnosh/mouthtwin`, tensor I/O của `mouthtwin-teeth.onnx`, và trạng thái gating của `abychkov/dental-fdi-detection` | `CHƯA XÁC MINH` | Xác nhận khả năng tải tự động và ranh giới pháp lý trước khi ghi chính thức vào `THIRD_PARTY.md` | Lead / WP implement F02 |
| Ngưỡng khoảng trống mất răng & ngưỡng confidence cờ `uncertain` (`THAM_SO_MO`) | `KHÔNG ĐỦ` | Không được hardcode trong code (`AGENTS.md` §2 luật 6); đưa vào config có người duyệt | Lead + Chuyên gia implant |

---

## 7. Danh mục Nguồn đã Xác minh (URL)

1. **MIC-DKFZ/ToothSeg (code & Apache-2.0):** https://github.com/MIC-DKFZ/ToothSeg
2. **ToothSeg Pretrained Checkpoints (Zenodo 14893540, CC BY 4.0):** https://zenodo.org/records/14893540
3. **ToothFairy2 Challenge (3D CBCT, CC BY-NC-SA 4.0):** https://toothfairy2.grand-challenge.org/
4. **DentalSegmentator Pretrained Model (Zenodo 10829674, 5 lớp 3D CBCT):** https://zenodo.org/records/10829674
5. **SlicerDentalSegmentator (3D Slicer extension):** https://github.com/gaudot/SlicerDentalSegmentator
6. **DrEnosh/mouthtwin (`mouthtwin-teeth.onnx`, CC BY-NC-SA 4.0):** https://github.com/DrEnosh/mouthtwin
7. **ricoleehduu/Dental-Segment (`Dataset002_ToothFDI`, 2D nnU-Net 52 lớp FDI):** https://github.com/ricoleehduu/Dental-Segment
8. **promitbhattacharjee/dental-panoramic-xray-segmentation (YOLOv8n-seg, AGPL-3.0):** https://huggingface.co/promitbhattacharjee/dental-panoramic-xray-segmentation
9. **abychkov/dental-fdi-detection (Transformer ONNX, Proprietary Non-Commercial):** https://huggingface.co/abychkov/dental-fdi-detection
10. **miquic/app-odonto-fdi-yolov8s (YOLOv8s FDI trên DENTEX):** https://huggingface.co/miquic/app-odonto-fdi-yolov8s
11. **miquic/app-odonto-diagnostico-yolov8s (YOLOv8s 4 bệnh lý DENTEX):** https://huggingface.co/miquic/app-odonto-diagnostico-yolov8s
12. **liodon-ai/dental-panoramic-detector (YOLO11n 3 bệnh lý, không FDI):** https://huggingface.co/liodon-ai/dental-panoramic-detector
13. **ibrahimethemhamamci/DENTEX (MICCAI 2023 official repo, code MIT / data CC BY-NC-SA 4.0):** https://github.com/ibrahimethemhamamci/DENTEX
14. **ibrahimethemhamamci/HierarchicalDet (DiffusionDet/Detectron2 baseline):** https://github.com/ibrahimethemhamamci/HierarchicalDet
15. **DENTEX Grand Challenge:** https://dentex.grand-challenge.org/
16. **DENTEX Dataset trên Hugging Face (CC BY-NC-SA 4.0):** https://huggingface.co/datasets/ibrahimhamamci/DENTEX
17. **Bài báo DENTEX (`arXiv:2305.19112`):** https://arxiv.org/abs/2305.19112
18. **Bài báo HierarchicalDet (`arXiv:2303.06500`):** https://arxiv.org/abs/2303.06500
19. **xyzlancehe/DentexSegAndDet (Hạng 1 DENTEX 2023, không file LICENSE):** https://github.com/xyzlancehe/DentexSegAndDet
20. **Bài báo DentexSegAndDet (`arXiv:2308.14161`):** https://arxiv.org/abs/2308.14161
21. **prabhursingh/panoramic-dental-charting (PyTorch Faster R-CNN + HiResCAM, MIT):** https://github.com/prabhursingh/panoramic-dental-charting
22. **JinweiZhu/ToothDetectionAndNumbering (Detectron2 Mask R-CNN trên Tufts, MIT):** https://github.com/JinweiZhu/ToothDetectionAndNumbering
23. **BurakKocDev/DentXplain (Anatomy-constrained FDI & review, MIT):** https://github.com/BurakKocDev/DentXplain
24. **simurgailab/tooth-detection-and-numbering-in-panoramic-radiographs:** https://github.com/simurgailab/tooth-detection-and-numbering-in-panoramic-radiographs
25. **tunisch/tooth-detection-and-numbering (YOLOv5, AGPL-3.0):** https://github.com/tunisch/tooth-detection-and-numbering
26. **h4ppy0wl/teeth_localization_and_numbering (TLNM — ảnh smartphone, không phải OPG):** https://github.com/h4ppy0wl/teeth_localization_and_numbering · https://arxiv.org/abs/2608.06275
27. **Tufts Dental Database (official portal):** http://tdd.ece.tufts.edu/
28. **IvisionLab / OdontoAI Open Panoramic Radiographs ($O^2PR$ / UFBA-UESC):** https://github.com/IvisionLab/OdontoAI-Open-Panoramic-Radiographs · https://odontoai.com/dataset/
29. **MedOtter/STS-2D-Tooth (CC BY 4.0, binary tooth mask):** https://huggingface.co/datasets/MedOtter/STS-2D-Tooth
30. **TL-pano Dataset (Zenodo 15038971, CC BY-NC-SA 2.0):** https://zenodo.org/records/15038971
31. **Detectron2 Installation Docs (không hỗ trợ Windows chính thức):** https://detectron2.readthedocs.io/en/latest/tutorials/install.html
32. **ONNX Runtime (MIT, hỗ trợ chính thức Windows x64 CPU):** https://onnxruntime.ai/ · https://pypi.org/project/onnxruntime/ · https://github.com/microsoft/onnxruntime
33. **Ultralytics Official License (AGPL-3.0 áp dụng cho cả weights & ONNX export):** https://www.ultralytics.com/license
34. **nnU-Net v2 (Apache-2.0) & RF-DETR (Apache-2.0):** https://github.com/MIC-DKFZ/nnUNet · https://github.com/roboflow/rf-detr
35. **Children's Dental Panoramic Radiographs Dataset (Figshare, CC0 1.0):** https://doi.org/10.6084/m9.figshare.c.6317013
