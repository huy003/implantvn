# ImplantVN — phản biện kỹ thuật và kế hoạch DEMO V1 tích hợp

Tài liệu đính kèm được coi là **nguồn yêu cầu dự án**, không phải bằng chứng ImplantVN đã chạy. Yêu cầu bất biến là một DEMO V1 duy nhất tích hợp đủ F01–F14, phạm vi implant đơn lẻ prosthetically driven, có hai đường ca R46 và R16, bác sĩ kiểm soát, không dùng để điều trị thật. Tài liệu cũng xác nhận từ phía người sáng lập rằng đã có CBCT DICOM gốc, IOS hai hàm và bite scan; ngược lại, quyền sử dụng dữ liệu, đúng hai ca phù hợp, pano thật, hãng implant, bảng giá, bác sĩ reviewer, ground truth và khả năng chạy các repo trên dữ liệu ImplantVN vẫn chưa được chứng minh. fileciteturn1file0 fileciteturn1file4

Kết luận kỹ thuật chính: **DEMO V1 có thể làm được ở mức prototype có bác sĩ sửa/duyệt, nhưng không có cơ sở để gọi là hệ thống lâm sàng đã thẩm định.** Điểm nghẽn không phải viewer hay 3D rendering; các phần đó đã có nguồn mở và sản phẩm thương mại giải quyết khá sâu. Điểm nghẽn thực sự là hệ tọa độ và provenance end-to-end, registration CBCT–IOS–bite, canal/sinus tại chính vị trí implant, crown CAD đủ dùng, catalog implant có quyền sử dụng, mô phỏng graft/nâng xoang không bị hiểu sai thành dự báo sinh học, và fail-closed khi dữ liệu hoặc bước duyệt chưa đạt. Bằng chứng khoa học hiện tại về segmentation mandibular canal cho thấy hiệu năng trung bình có triển vọng nhưng độ dị thể lớn, external validation còn hạn chế và expert verification vẫn cần thiết; một meta-analysis 2026 báo pooled DSC khoảng 0,826 và HD95 có prediction interval kéo tới 6,11 mm, tức một Dice “đẹp” không đủ chứng minh clearance an toàn ở site implant. citeturn772354search0turn772354search3

## REPO_AUDIT.md

### Kết luận audit

Không repo nào trong danh sách có thể được lấy nguyên trạng làm “ImplantVN”. Cách ít rủi ro nhất là dùng **3D Slicer/Slicer-FSP làm engine và UI chính cho V1**, tái sử dụng DentalSegmentator/Segment Editor/VTK/ITK cùng các module registration, rồi viết extension ImplantVN bao bọc workflow F01–F14. DenCT rất hấp dẫn nếu mục tiêu là web product, nhưng thêm web frontend + Python/GPU backend + Slicer/headless geometry sẽ tạo thêm một lớp đồng bộ tọa độ, dữ liệu và package đúng vào giai đoạn mà dự án chưa có baseline chạy. Với 3–5 tháng, chọn web-first làm UI chính làm tăng xác suất trượt critical path. Đây là đánh giá kiến trúc, không phải kết quả benchmark. fileciteturn1file1

**DenCT / Dental-CBCT-Viewer.** Repo hiện mô tả React + TypeScript, Cornerstone3D, MPR, panoramic reconstruction, cross-section, measurements, implant planning, safety clearances, 3D và PDF; repo hiện trỏ tới release v1.5.0 qua Zenodo và ghi MIT, đồng thời chính tác giả cảnh báo đây là research/demonstration software, không phải thiết bị y tế được chứng nhận và không dành cho treatment planning hay precise measurement lâm sàng. Nó có test Vitest và Playwright theo README. Giá trị cao nhất với ImplantVN là tham khảo UI/interaction và các bài toán pano/implant visualization; không nên dùng nó làm nguồn chân lý đo xương cho V1 nếu chưa kiểm chứng physical coordinate pipeline. Đáng chú ý, README hiện còn có bone-quality heuristic từ CBCT gray value; điều này không nên bê nguyên sang ImplantVN vì systematic review cho thấy CBCT gray value không thể đơn giản coi là HU chuẩn khi không có calibration phù hợp. citeturn930765view0turn814814search6turn772354search4

**Slicer-FSP.** Đây là repo gần nhất với workflow mục tiêu: CBCT/IOS preparation, AI dental segmentation, registration, implant planning, virtual prosthetic, surgical data export và surgical-guide design trong 3D Slicer. README hiện công bố binary v1.2.0, yêu cầu các extension DentalSegmentator, SegmentEditorExtraEffects, SlicerIGT, SlicerMorph, SurfaceWrapSolidify và thêm `pyacvd`, `fpdf`; license công bố Apache-2.0. Điểm tích cực là tất cả thao tác imaging/mesh/transforms có thể cùng nằm trong MRML scene. Điểm cần phản biện: repo tự nhận “fully integrated workflow” không phải bằng chứng nó đã xử lý đúng ImplantVN R46/R16, không chứng minh graft geometry, report provenance, Vietnamese agent, price engine hay validation trên ca Việt Nam. citeturn930765view1

**DentalSegmentator.** Đây là baseline thực dụng nhất cho mandible/maxilla/teeth/mandibular canal. Repo nói tương thích Slicer ≥5.8, tự cài PyTorch, PyTorch Lightning, nnU-Net v2 và model weights; output chính gồm maxilla/upper skull, mandible, upper teeth, lower teeth và mandibular canal. Không có output sinus riêng trong danh sách đó, nên tài liệu ImplantVN đúng khi không được suy “có maxilla thì có sinus floor”. Repo cũng ghi Apple Silicon/macOS hiện không có GPU acceleration cho extension này và khuyến nghị tối thiểu 32 GB RAM khi gặp OOM trên Linux/WSL; vì vậy MacBook Pro M1 16 GB không phải máy inference 3D phù hợp để trông chờ live segmentation ổn định. Có issue gần đây liên quan nnU-Net/Slicer, nên phải pin Slicer và extension build thay vì “latest”. citeturn930765view2turn814814search13

**ToothSeg.** Code chính thức cho tooth instance segmentation và numbering; cần working nnU-Net setup, có checkpoint ToothFairy2 trên Zenodo và inference pipeline hai nhánh semantic/instance. Repo cho thấy training cấu hình tham chiếu dùng 4–8 GPU, cho thấy đây không phải lựa chọn fine-tune nhẹ trên M1 16 GB. Quan trọng hơn về license: code và weights phải xét riêng. Checkpoint công khai được train trên ToothFairy2; nếu dataset nguồn có điều kiện phi thương mại thì phải xác minh downstream-weight license trước khi nhúng vào sản phẩm thương mại. Không được suy từ Apache-2.0 của source rằng checkpoint hoặc training data cũng Apache-2.0. citeturn930765view3turn822861search4

**DENTEX và HierarchicalDet.** Đây là nguồn pano/FDI hữu ích nhưng không phải pipeline implant. DENTEX hiện nêu dữ liệu challenge theo FDI và trang repo ghi dataset CC BY-NC-SA 4.0, code MIT; HierarchicalDet là code baseline MICCAI 2023, dùng nhánh Detectron2/DiffusionDet và repo công bố MIT cho code. Có một bất nhất đáng audit: trang HierarchicalDet hiện nói data CC BY-SA 4.0 trong khi DENTEX nói CC BY-NC-SA 4.0. Vì hai repo còn nói dataset là cùng dữ liệu, **không được chọn license thuận lợi hơn theo ý mình**; phải kiểm tra license chính thức tại asset tải cụ thể trước khi dùng. Đây là một red flag thực tế cho commercial path. citeturn694009search0turn694009search1

**SlicerAutomatedDentalTools.** Có AMASSS, ALI-CBCT/IOS, ASO, AReg và các CLI registration/orientation; repo công bố Apache-2.0, Slicer 5.6+, Python dependencies như torch, torchvision, nibabel, numpy, scipy, requests, nhưng trained networks phải tải riêng. Nó đáng dùng để thử IOS/CBCT registration và orientation, nhưng không nên biến thành dependency “all-in-one”: module có lịch sử version Slicer riêng và nhiều model ngoài source tree. Với V1, chỉ import đúng module/algorithm nào chứng minh vượt baseline landmark + rigid/robust ICP. citeturn701758search4turn701758search5

**DentCraft.** Đây là repo CAD crown nguồn mở đang phát triển, Rust, có desktop và CLI, build bằng `cargo`, dual MIT/Apache-2.0 theo GitHub. Repo có margin, insertion axis, crown fitting, contacts/thickness và test geometry, nhưng tự ghi chưa production-ready và chưa cleared/certified medical device. Nó hữu ích hơn CrownFusion cho V1 vì deterministic CAD + manual review phù hợp mục tiêu demo; tuy nhiên workflow mô tả chủ yếu là crown-on-preparation, còn ImplantVN cần crown cho edentulous single-site dựa vào hai răng kề, antagonist và implant axis. Phần đó vẫn phải code adapter riêng hoặc dùng tooth library/wax-up thủ công. citeturn694009search3turn930765view4

**CrownFusion.** Đây hiện chưa phải dependency dùng được: repo mới chỉ có vài commit và README nói “Code and data to come”; thư mục data cũng nói FDI16 Crown Dataset sẽ công bố sau. Bài báo mới tháng 11/2026 mô tả latent diffusion và dataset 11.513 IOS, nhưng source repo tại thời điểm audit chưa cung cấp implementation để tái lập. Vì vậy nó chỉ là research reference, không được đưa vào critical path V1. citeturn701758search0turn701758search1turn701758search8

**CrownBench.** Đây là benchmark chứ không phải crown generator. Paper MICCAI 2026 nhấn mạnh một vấn đề rất đúng cho ImplantVN: geometric similarity không đủ để đánh giá crown vì vẫn có thể có occlusal interference hoặc open contacts; họ đề xuất metrics feasibility/quality liên quan occlusal và proximal contact. ImplantVN nên mượn triết lý metric này cho F08, nhưng license của repo/dataset chưa được web index làm rõ đủ để coi là asset tái sử dụng thương mại. citeturn471734search0turn701758search3

**dentistry-implant-planner.** Giá trị lớn nhất của repo này không phải model mà là tư duy error budgeting và refuse-to-grade: repo mô tả việc đánh giá clearance dựa trên measured segmentation error và từ chối verdict thay vì đoán. Code được nêu MIT nhưng weights segmentation dựa ToothFairy3 CC BY-NC-SA 4.0 và không nằm trong repo. Đây là mẫu fail-closed nên học, nhưng không phải model dependency có thể clone là chạy inference đầy đủ. citeturn241859search2turn930765view5

**3D Slicer.** Slicer dùng BSD-style license, hỗ trợ custom proprietary application, nhưng dự án nói rõ binary phân phối không được approved cho clinical use và người phân phối chịu trách nhiệm tuân thủ. Đây là lựa chọn engine phù hợp nhất vì MRML transforms, volume rendering, Segment Editor, VTK/ITK và Python đều nằm chung một coordinate-aware platform. License Slicer cũng không tự “lan” quyền sang extension, model, dataset, implant CAD asset hay font; từng asset vẫn phải có Software Bill of Materials và provenance riêng. citeturn241859search3turn241859search5

**Proof-of-execution thực tế trong phiên nghiên cứu này:** tôi đã thử `git ls-remote` trực tiếp từ môi trường thực thi đối với toàn bộ 12 repo để lấy HEAD commit, nhưng container không resolve được `github.com`, nên không thể clone/build/test từ terminal. Vì vậy tôi **không ghi bất kỳ kết quả “đã cài/đã chạy” nào**. Thông tin version ở trên là bằng chứng từ GitHub/README qua web, không phải execution. Lệnh tái lập đầu tiên nên là:

```bash
git clone --filter=blob:none <repo>
cd <repo>
git rev-parse HEAD
git submodule status --recursive
find . -maxdepth 2 \( -iname 'LICENSE*' -o -iname 'requirements*.txt' -o -iname 'pyproject.toml' -o -iname 'package*.json' -o -iname 'Cargo.lock' \) -print
```

Sau đó pin bằng commit SHA trong `third_party.lock.yaml`; không pin `main`.

## ARCHITECTURE.md

### Chọn UI và topology

**Chọn desktop-first: một 3D Slicer custom application/extension tên ImplantVN là UI chính duy nhất của DEMO V1.** Không chạy song song DenCT như frontend production trong V1. Có thể lấy thiết kế interaction từ DenCT, nhưng mọi CBCT, mesh, segmentation, transform, crown, implant và graft được biểu diễn trong cùng MRML scene. Lựa chọn này giảm một boundary serialization và một hệ tọa độ so với kiến trúc React ↔ API ↔ Slicer. Slicer-FSP đã chứng minh về mặt source rằng workflow CBCT/IOS/registration/implant/prosthetic có thể cùng nằm trong Slicer, dù chưa chứng minh đúng cho ImplantVN. citeturn930765view1turn241859search3

Dependency graph V1 nên là:

```text
Case intake / rights gate
        |
        v
DICOM integrity + orientation ---- pano import/reconstruction
        |                                 |
        v                                 v
CBCT canonical volume                 pano FDI candidates
        |
        +--> anatomy segmentation --> clinician review gate A
        |                              |
        |                              v
        |                         approved masks
        |
IOS upper/lower + bite --> normalization --> CBCT-IOS registration
                                          |
                                          v
                                   review gate B
                                          |
                           +--------------+--------------+
                           |                             |
                           v                             v
                    crown/wax-up                    site geometry
                           |                             |
                           +----------> implant candidates
                                            |
                                      review gate C
                                            |
                                    deficiency geometry
                                            |
                          clinician-authored target bone
                                            |
                                    graft/sinus sim
                                            |
                                      review gate D
                                            |
                             option comparison + pricing
                                            |
                                 agent from structured JSON
                                            |
                                  PDF / JSON / PNG / mesh
```

### Hệ tọa độ và transforms

DICOM patient space phải được giữ nguyên **LPS millimetres** làm canonical physical frame của imaging backend. 3D Slicer hiển thị và nhiều MRML APIs sử dụng RAS, nên conversion phải là một transform rõ ràng `T_RAS_from_LPS = diag(-1,-1,1,1)`, không được âm thầm flip mesh khi import/export. Mỗi IOS phải có `T_CBCT_LPS_from_IOS_native`; bite hoặc scanner transform phải được lưu nguyên bản cùng source units và handedness. Không bao giờ “bake” transform rồi vứt history; tất cả derived mesh phải trỏ tới parent transform hoặc snapshot transform matrix đã hash. Đây là thiết kế cần unit-test bằng phantom chứ không chỉ nhìn thấy “có vẻ khớp”.

Schema transform tối thiểu:

```json
{
  "transform_id": "xfm-uuid",
  "source_frame": "ios_upper_native",
  "target_frame": "cbct_lps_mm",
  "matrix_4x4": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
  "method": "landmark_then_robust_icp",
  "units_source": "mm",
  "units_target": "mm",
  "handedness_checked": true,
  "residual": {
    "rms_mm": null,
    "p95_mm": null,
    "reference_surface": "teeth_approved_v3"
  },
  "review": {"status": "pending"},
  "software": {"name": "...", "version": "...", "commit": "..."}
}
```

### Job boundaries và fail-closed

Job dài phải bất biến theo input hash: `SEGMENT_CBCT`, `REGISTER_IOS`, `GENERATE_CROWN_BASELINE`, `EVALUATE_IMPLANT_CANDIDATES`, `BUILD_AUGMENTATION`, `RENDER_REPORT`. Mỗi job nhận input artifact IDs và tạo output mới; không overwrite mask/crown/plan đã duyệt. `AI_RESULT` và `CLINICIAN_EDITED` phải là hai revision riêng. Report chỉ được sinh từ revision `APPROVED_FOR_DEMO_REPORT`.

Các gate fail-closed bắt buộc gồm: sai/mất spacing hoặc orientation DICOM; left-right test fail; IOS không xác định được unit; registration thiếu đủ răng tương ứng; canal/sinus chưa review tại ROI; implant CAD asset không rõ kích thước thực; catalog version không có; giá quá hạn; augmentation chưa clinician-indicated; agent gặp field `null`; bất kỳ transform provenance nào đứt. Khi fail, UI vẫn cho xem dữ liệu nhưng planner phải chuyển state thành `BLOCKED`, không trả lời “implant phù hợp”.

### Pano/FDI và CBCT anatomy

F02 không nên train model mới trong V1. Nếu có pano thật có quyền dùng, baseline dùng DENTEX/HierarchicalDet hoặc detector khác đã audit license, sau đó áp dental-arch ordering và clinician correction. Nếu không có pano thật, pano reconstructed từ CBCT được hiển thị với source type `CBCT_DERIVED_PANORAMIC`, không được tính là validation trên panoramic radiography. DENTEX có FDI annotation nhưng nguồn public có hạn chế license nên phù hợp proof-of-concept nghiên cứu trước, không phải mặc định commercial asset. citeturn694009search0

F04 nên dùng DentalSegmentator cho bone/teeth/canal baseline; **sinus phải là lane riêng**. Nếu không tìm được model sinus có license và performance đủ rõ trong tuần đầu, V1 vẫn giữ F04 bằng semi-automatic Segment Editor threshold/paint/scissors + clinician approval. Đây không phải “cắt chức năng”; đó là cách đạt feature thật mà không giả tự động. Canal cũng phải cho sửa thủ công, vì evidence tổng hợp hiện cho thấy generalization chưa đủ để dùng tự trị. citeturn930765view2turn772354search0

### Đo xương và implant planner

Mọi phép đo lấy từ geometry approved, không lấy từ pixel distance UI. Với implant axis `a`, tạo orthogonal cross-section frame tại site; ridge width là intersection giữa approved bone surface với các planes đã định nghĩa; clearance là signed/minimum distance từ implant solid tới risk-structure surface. Kết quả phải có `raw_distance_mm` và `error_budget_mm`; chỉ có `effective_margin_mm = raw - error_budget` nếu error budget đã được validation trên phantom và ca review. ITI khuyến cáo planning prosthetically driven và nêu safety margin 2 mm đối với guided implant surgery, nhưng ImplantVN không nên hardcode 2 mm thành luật universal cho mọi workflow; nó phải là clinical-policy profile do bác sĩ/pháp chế phê duyệt, đặc biệt vì V1 chưa phải guided-surgery system đã validated. citeturn772354search6turn772354search7

F06 không được xuất “HU” hoặc D1–D4 như một kết quả định lượng đáng tin cậy từ CBCT không hiệu chuẩn. Review 2021 kết luận không đủ cơ sở chuyển trực tiếp gray value CBCT sang HU; review mới hơn cho thấy có tương quan nhưng vẫn cần calibration và chưa có conversion equation universal. V1 nên lưu morphology/cortical appearance và clinician assessment, không biến gray value thành quyết định implant. citeturn772354search4turn772354search5

### Registration IOS/bite và crown

F07 nên chạy `initial landmarks -> rigid point-to-point -> robust surface ICP` trên các răng ổn định, loại vùng soft tissue/restoration bất lợi. QC phải lưu residual distribution và clinician visual inspection ở ít nhất ba vùng; RMS thấp không đủ nếu biến dạng/đảo hàm. ITI cũng khuyến cáo alignment surface scan với volumetric imaging để hỗ trợ prosthetic planning. citeturn772354search6

F08 nên dùng **tooth-library/wax-up bán tự động**, không dùng CrownFusion ở critical path vì code chưa phát hành đầy đủ. Crown được scale/position từ arch, neighbours và antagonist, sau đó tính penetration/proximity maps và bác sĩ/prosthodontist sửa. CrownBench cung cấp lý do khoa học để không dùng Chamfer distance làm acceptance duy nhất: một crown hình học “giống” vẫn có thể sai contact/occlusion. citeturn701758search0turn701758search3

### Graft/nâng xoang, options, agent và report

F10/F11 phải là geometry engine chứ không phải “AI dự đoán ghép xương”. `deficiency = required_envelope(plan, clinician_policy) - current_bone`; `planned_augmentation = clinician_target_bone - current_bone`. Với sinus lift, target vùng tăng thể tích phải do bác sĩ vẽ/chỉnh trong ROI liên quan sinus floor; UI bắt buộc gắn nhãn “mô phỏng hình học dự kiến, không dự đoán lành thương hoặc lượng vật liệu thực”. Thể tích tính bằng voxel Boolean hoặc watertight mesh volume và kiểm tra bằng synthetic phantom.

F12 chỉ so các phương án đã được clinician mark `eligible`; F13 lấy giá từ `price_catalog_version`, tuyệt đối không dùng ngân sách bệnh nhân để hạ clinical constraints. F14 report dùng deterministic template; LLM chỉ tạo diễn giải từ structured fields đã duyệt. Mọi số đo, implant model, giá, volume và cảnh báo phải được render trực tiếp từ JSON, không cho LLM tự viết số.

Report schema lõi:

```json
{
  "schema_version": "1.0",
  "case_id": "IVN-ANON-...",
  "site_fdi": 46,
  "sources": [],
  "qc": {},
  "anatomy_revisions": {},
  "registration": {},
  "measurements": [],
  "prosthetic_plan": {},
  "implant_options": [],
  "augmentation": {},
  "cost_options": [],
  "limitations": [],
  "approvals": [],
  "provenance": {
    "app_version": "",
    "repo_lock_hash": "",
    "model_manifest_hash": "",
    "generated_at": ""
  }
}
```

### Commercial benchmark và khoảng trống

Implant planning + CBCT + IOS + prosthetically driven workflow **không phải khoảng trống thị trường**. coDiagnostiX hiện quảng bá CBCT/STL, automatic nerve detection, IOS connectivity, prosthetically driven planning, implant libraries và surgical-guide workflow; DTX Studio Implant 3.5 mô tả CBCT, surface scans, prosthetic information và export surgical plan; exoplan được đăng ký như dental treatment application software cho CBCT/optical scans/virtual prosthetic/surgical guides. Blue Sky Plan cung cấp CBCT planning, implant/surgical guides và AI/automation; giá công bố cho Premium hiện là 39 USD/tháng, chưa gồm export credits. citeturn282262search0turn282262search6turn282262search2turn282262search3turn282262search4

Khoảng trống tiềm năng của ImplantVN vì vậy không phải “AI implant planner đầu tiên”. Nó là **workflow Việt hóa và audit-friendly** nối pano + CBCT + IOS/bite + prosthetic-first + clinician-authored graft/sinus geometry + cost/report tiếng Việt, với provenance và fail-closed rõ. Chưa có bằng chứng thị trường trong nghiên cứu này chứng minh tổ hợp đó là độc quyền hoặc đủ tạo moat; muốn tuyên bố lợi thế cạnh tranh phải có customer discovery và patent/FTO search riêng.

## IMPLEMENTATION_BACKLOG.md

Backlog dưới đây giữ đúng **một lần bàn giao DEMO V1**; các nhóm chỉ là workstream nội bộ. Tổng estimate feature engineering là khoảng **1.190 giờ**, chưa gồm khoảng 250–350 giờ cho integration harness, packaging, security review và defect buffer. Với ba kỹ sư và 16 tuần, giả sử 35 giờ productive/người/tuần, năng lực lý thuyết là 1.680 giờ; do đó 4 tháng chỉ vừa đủ nếu đội có kinh nghiệm đúng domain và tái sử dụng được Slicer ecosystem. fileciteturn1file2

| Feature | Giờ | Acceptance criteria bắt buộc |
|---|---:|---|
| F01 Intake/QC | 50 | Import DICOM series + upper/lower IOS + bite; pano optional; verify UID/spacing/orientation/unit; case manifest; rights state; corrupted/missing data chuyển BLOCKED. |
| F02 Pano/FDI | 70 | Hiển thị pano source type; tooth candidates + FDI + missing-site candidate; clinician sửa được; R46/R16 có state confirmed; không dùng pano đo buccolingual bone. |
| F03 CBCT viewer | 90 | Linked axial/coronal/sagittal + curved pano/cross-section; physical mm; windowing; 3D; screenshot; coordinate phantom test pass. |
| F04 Anatomy | 140 | Bone/teeth/canal/sinus ROI có segmentation revision; AI hoặc semi-manual được ghi đúng provenance; clinician review gate; canal path/sinus floor editable. |
| F05 Bone measurement | 80 | Ridge height/width đa depth, distance roots/canal/sinus; measurement plane lưu được; reload không đổi kết quả vượt tolerance phantom. |
| F06 Bone morphology | 30 | Không xuất pseudo-HU/D1–D4 như fact; fields cho cortical/trabecular morphology + clinician text; disclaimer cố định. |
| F07 Registration | 120 | Upper/lower/bite và CBCT cùng frame; transform matrix versioned; left/right/unit tests; RMS/p95 + visual QC; fail registration chặn planner. |
| F08 Crown CAD | 140 | Crown R46/R16 tạo từ library/baseline; translation/rotation/scale/local edit; neighbour/antagonist collision/proximity map; clinician approval. |
| F09 Implant planner | 130 | Catalog versioned; implant solid geometry theo real dimensions; 1–3 candidates; prosthetic-axis relation; clearance table; rejected candidate có reason. |
| F10 Bone deficiency | 60 | Site envelope/implant exposure map; distinguish current bone vs desired envelope; no automatic clinical indication. |
| F11 Graft/sinus sim | 110 | Clinician indication required; target bone editable; Boolean volume mm³; before/after; synthetic volume test; label “planned geometry”. |
| F12 Compare | 45 | Side-by-side approved alternatives; same units and risk metrics; clinician eligibility state; no price-based clinical override. |
| F13 Price | 35 | Versioned clinic price catalog; itemized totals; range/unknown support; stale catalog warning; no invented price. |
| F14 Export/report | 90 | PDF + JSON + PNG + research mesh; all values trace to artifact/revision; reviewer/time; limitations; report regenerates deterministically. |

**Critical path:** F01/F03 → coordinate tests → F04 → F07 → F08 → F09 → F10/F11 → F12/F13/F14. Pano F02 có thể chạy song song nhưng không được làm chậm geometry core. Agent chỉ bắt đầu sau khi schemas F05/F09/F11/F13 ổn định; viết agent sớm hơn chỉ tạo demo text đẹp nhưng số liệu chưa đáng tin.

Tuần nội bộ hợp lý: tuần 1–2 repo/environment audit + geometry phantom + hai case manifests; tuần 3–5 viewer/segmentation/review; tuần 5–8 registration/crown; tuần 8–11 implant/graft; tuần 11–13 compare/price/report; tuần 13–16 integration, negative tests, packaging và rehearsal. Đây là đúng một Demo V1 cuối kỳ, không phải nhiều demo release. fileciteturn1file3

Proof-of-execution nên bắt đầu trên public/test data có quyền dùng. DentalSegmentator README chỉ thẳng tới CBCT Dental Surgery sample của 3D Slicer, nên đó là smoke test tốt cho import/segmentation, nhưng trước khi đưa ảnh/output vào investor deck phải kiểm tra license của chính sample. Với pano, DENTEX có public data nhưng non-commercial restriction xuất hiện ở repo DENTEX; do đó chỉ dùng cho internal technical benchmark cho tới khi legal review xác nhận mục đích demo. citeturn930765view2turn694009search0

Reproducible test pack cần có ít nhất các lệnh logic sau, nhưng **chưa được chạy thành công trong môi trường nghiên cứu này do không có DNS ra GitHub**:

```bash
# Environment inventory
python --version
nvidia-smi
git rev-parse HEAD

# Slicer
Slicer --version

# Geometry unit tests
pytest tests/test_lps_ras.py
pytest tests/test_transform_roundtrip.py
pytest tests/test_known_distance_phantom.py
pytest tests/test_known_volume_phantom.py

# Integration
pytest tests/test_case_manifest.py
pytest tests/test_fail_closed.py
pytest tests/test_report_provenance.py
```

## DATA_AND_ANNOTATION_SOP.md

### Trạng thái dữ liệu

**[Người sáng lập xác nhận]** CBCT DICOM gốc, IOS hai hàm và bite scan có sẵn; có nguồn dữ liệu từ phòng khám implant. **[Chưa kiểm chứng]** đúng bộ đồng bộ cho R46/R16, pano thật, quyền dùng cho demo gọi vốn/train/commercial, consent, implant library, bảng giá và reviewer. Việc “phòng khám có dữ liệu” không phải permission để upload lên cloud, LLM API hay Colab. fileciteturn1file5

### Intake và ẩn danh

Mỗi case được copy vào vùng `quarantine/` read-only; chạy DICOM inventory trước khi de-identification. Không sửa pixel gốc. Tạo mapping patient→anonymous ID ở vault tách biệt. Với DICOM phải quét patient/study/series tags, private tags, burned-in annotations, file path và thumbnails. IOS/PLY/OBJ cũng cần kiểm tra comment/header, tên file và texture ảnh. Sau de-ID, một reviewer khác kiểm tra lại metadata và visual overlays trước khi data sang `approved_demo/`.

Tại Việt Nam, từ 01/01/2026 Luật Bảo vệ dữ liệu cá nhân 91/2025/QH15 có hiệu lực; Nghị định 356/2025/NĐ-CP hướng dẫn và Nghị định 13/2023 hết hiệu lực cùng thời điểm. Luật quy định quyền của chủ thể như biết, đồng ý/không đồng ý, truy cập/chỉnh sửa, yêu cầu xóa/hạn chế xử lý; hoạt động dùng nền tảng ở ngoài Việt Nam để xử lý dữ liệu thu thập tại Việt Nam có thể thuộc chuyển dữ liệu xuyên biên giới và phải lập hồ sơ đánh giá tác động theo Điều 20 cùng hướng dẫn tại Nghị định 356. Vì vậy “đã ẩn danh” không được dùng như câu thần chú miễn mọi nghĩa vụ; trước khi gửi dữ liệu bệnh nhân ra dịch vụ nước ngoài phải có legal/privacy review cụ thể. citeturn736452search0turn699100search5turn699100search6turn699100search9

SOP quyền sử dụng nên có các cờ riêng: `care_use`, `internal_dev`, `research`, `investor_demo`, `model_training`, `external_processor`, `cross_border`, `commercial_product`. Một consent/contract chỉ bật đúng những cờ được ghi. Không suy “research = training = commercial demo”.

### Annotation protocol

Pano: box/mask từng răng cần thiết, FDI, missing site, uncertainty flag. CBCT: jaw/bone, teeth/root ROI, mandibular canal, sinus cavity/floor ROI; với R46 và R16 cần annotation tập trung quanh planned site thay vì chỉ toàn skull. Registration: 6–12 landmark pairs phân bố quanh arch và surface regions chấp nhận/reject. Implant planning: crown target, axis, implant candidate, clinician accepted/rejected reason. Augmentation: clinician indication trước; target surface/volume sau; tuyệt đối không gán “cần graft” chỉ từ thuật toán.

Ít nhất một subset validation phải có hai reviewer độc lập rồi adjudication. Đối với canal/sinus, disagreement phải lưu chứ không overwrite; nó cung cấp estimate human variability để diễn giải model error. Data split theo patient, không theo slices; test set không được dùng để sửa model hoặc tune acceptance threshold. Các meta-analysis gần đây chỉ ra thiết kế evaluation yếu có thể cho performance có vẻ cao hơn; vì vậy patient-level split và external cases là bắt buộc khi đi qua demo. citeturn772354search0

### Dataset/model/assets inventory

Mỗi artifact phải có manifest riêng:

```yaml
asset_id:
type: code|weights|dataset|mesh|font|implant_library
source:
version_or_commit:
license_spdx:
license_text_hash:
commercial_use: yes|no|unknown
redistribution: yes|no|unknown
training_data_provenance:
patient_data: yes|no
reviewed_by:
review_date:
```

Đây là nơi phải tách code license khỏi weights/dataset. DENTEX là ví dụ rõ: code MIT nhưng dataset có non-commercial term trên repo hiện tại. dentistry-implant-planner cũng nói code MIT nhưng segmentation weights thuộc điều kiện ToothFairy3 khác. citeturn694009search0turn241859search2

## CLINICAL_VALIDATION_PLAN.md

### Mục tiêu validation

DEMO V1 cần chứng minh **technical correctness trên ca chọn lọc**, không chứng minh clinical safety/generalization. R46 và R16 là showcase + integration acceptance, không phải sample size nghiên cứu. Một sản phẩm thương mại để hỗ trợ diagnosis/treatment planning có thể rơi vào phạm vi thiết bị y tế vì Nghị định 98/2021 định nghĩa phần mềm phục vụ chẩn đoán/điều trị trong khung thiết bị y tế; văn bản hợp nhất 2026 và Thông tư 24/2026 tiếp tục khung quản lý theo mức rủi ro. Việc phân loại cụ thể ImplantVN phải do đơn vị regulatory đủ thẩm quyền đánh giá theo intended use cuối cùng; không thể kết luận class chỉ từ tài liệu demo này. citeturn736452search8turn736452search11turn609545search0

### Phantom tests trước patient cases

Phantom 1: synthetic DICOM cuboid/spheres với spacing anisotropic, rotation và known distances; verify DICOM→Slicer→export roundtrip trong mm. Phantom 2: two meshes có known rigid transform, inject noise/outliers; registration phải recover transform trong predefined tolerance. Phantom 3: cylinder implant và tubular “nerve” với exact clearance; planner phải trả đúng signed distance. Phantom 4: watertight augmentation solids 1.000, 2.500, 5.000 mm³; Boolean volume phải giữ tolerance qua save/reload. Phantom 5: explicit LPS/RAS left-right marker; test phải fail nếu một axis flip.

Ngưỡng nghiệm thu phantom nên được đặt chặt hơn image uncertainty, ví dụ numerical geometry ≤0,05–0,10 mm và volume relative error ≤1% trên synthetic solids, vì đây là lỗi phần mềm chứ không phải lỗi segmentation. Đây là **mục tiêu engineering đề xuất**, chưa phải tiêu chuẩn lâm sàng đã được chứng minh.

### Segmentation và measurement

Canal: Dice, ASD, HD95, centreline/site surface error và quan trọng nhất là error của **implant-to-canal clearance** tại ROI. Sinus floor: point/surface distance tại vùng R16. Bone measurement: hai bác sĩ đo height/width theo cùng plane definition; báo MAE, bias và Bland–Altman 95% limits. Registration: RMS/p95 surface residual + selected landmark error + pass/fail visual review; không dùng chỉ một metric.

Không nên chọn “Dice ≥0,9 = đạt”. Evidence 2026 cho mandibular canal cho pooled Dice quanh 0,8 nhưng heterogeneity rất lớn và HD95 có tail đáng kể; site-level error mới liên quan trực tiếp planner. citeturn772354search0turn772354search3

### Crown, implant, graft và report

Crown: kiểm tra proximal gap/contact, occlusal penetration/contact distribution, minimum material thickness nếu applicable, clinician acceptability và số lần manual adjustment. CrownBench cho thấy metrics hình học generic không phản ánh đầy đủ feasibility function. citeturn701758search3

Implant: test geometry với catalog dimensions, root/canal/sinus distances và boundary breach. Không tự động label “safe”; UI có thể label `meets_configured_geometric_constraints` sau clinician-approved policy. Guided-surgery literature/ITI báo sai lệch placement thực tế vẫn tồn tại nên virtual plan không đồng nghĩa surgical outcome. citeturn772354search7

Graft/sinus: validate chỉ volume computation và reproducibility của virtual target, không validate biological outcome. Clinician review phải xác nhận contour “phù hợp để giải thích phương án” chứ không xác nhận đây là lượng graft thật cần dùng.

Agent/report: build golden JSON tests. Với 100 report scenarios có `null`, stale price, rejected plan, failed registration và chưa duyệt, acceptance là **0 fabricated numeric facts** và **0 report phát hành khi approval gate thiếu**. Nếu agent không thể trả lời từ structured data, câu trả lời phải là “chưa có dữ liệu/đang chờ bác sĩ duyệt”.

### Kịch bản R46 và R16

R46 pass khi: import đủ dataset; FDI 46 clinician-confirmed; mandibular canal reviewed; bone measurements có plane provenance; IOS/bite registration pass; crown approved; implant candidate từ catalog thật; clearance được tính; nếu bác sĩ chỉ định augmentation thì target + volume; options, pricing và report hoàn tất.

R16 pass tương tự nhưng bắt buộc sinus floor/cavity review và residual bone height. Nếu bác sĩ không chỉ định sinus lift, demo không được giả lập nâng xoang như một “khuyến nghị”; để chứng minh F11 sinus path, cần chọn ca mà bác sĩ thực sự cho phép mô phỏng hoặc dùng public/synthetic case để kiểm tra tính năng.

### Stop conditions

Không có permission hợp lệ; DICOM physical space không xác minh được; left/right hoặc unit mismatch; canal/sinus ROI không review; registration fail; implant catalog asset chưa xác minh; giá không có version; clinician không nhận trách nhiệm review; report provenance đứt. Trong các trường hợp đó, V1 có thể tiếp tục viewer/annotation nhưng không được xuất plan đã duyệt.

## COST_AND_STAFFING.md

### Nhân sự tối thiểu

Tối thiểu thực tế là: một lead engineer/medical imaging architect full-time; một imaging/ML engineer; một 3D/CAD/full-stack engineer; bác sĩ implant part-time có lịch review cố định; prosthodontist hoặc dental technician theo buổi ở F08; QA/regulatory/privacy part-time. Nếu lead không hiểu DICOM geometry và Slicer, dự án cần thêm specialist thay vì “học trong lúc làm”, vì coordinate/registration là critical path. Tài liệu gốc cũng đã cảnh báo một lập trình viên thiếu kinh nghiệm medical imaging khó đạt phạm vi này trong 3–5 tháng. fileciteturn1file2

Khối lượng 1.190 giờ feature + khoảng 300 giờ integration/QA = khoảng 1.490 giờ kỹ thuật. Dải ngân sách 200–500 triệu tương đương blended khoảng **134 nghìn–336 nghìn VND/giờ** nếu toàn bộ 1.490 giờ đều tính vào ngân sách; mức thấp 200 triệu gần như không có chỗ cho senior specialist, bác sĩ, legal/privacy, GPU và contingency cùng lúc. Vì thế **200 triệu là kịch bản rất căng**, chỉ hợp lý nếu founder tự làm phần đáng kể, specialist làm part-time/discount và các repo chạy thuận lợi. **350–500 triệu hợp lý hơn cho prototype tích hợp**, nhưng vẫn không phải ngân sách cho clinical product/regulatory validation. Các con số vẫn là estimate, không phải báo giá thị trường đã khảo sát. fileciteturn1file3

Một phân bổ thực dụng ở mức khoảng 400–500 triệu: lead 450–550 giờ; imaging/ML 350–450 giờ; 3D/CAD/UI 400–500 giờ; QA/DevOps 100–150 giờ; clinician/prosthetic review 40–80 giờ; hạ tầng và privacy/legal review tách riêng. Nếu ngân sách bị khóa gần 200 triệu, phải giảm **automation**, không được giảm F01–F14: sinus segmentation chuyển semi-manual, crown dùng library + manual adjustment, pano dùng pretrained + correction, augmentation clinician-drawn. Như vậy feature vẫn tồn tại thật nhưng không giả là AI tự động.

### Timeline 3–5 tháng

**3 tháng:** không đáng tin với scope hiện tại trừ khi đã có đội giàu kinh nghiệm, repo đã build sẵn, hai case sạch, catalog và reviewer đầy đủ. Hiện chưa có bằng chứng đó, nên không nên cam kết 3 tháng.

**4 tháng:** khả thi nhưng căng với ba kỹ sư thực sự full-time, architecture desktop-first, không viết web frontend thứ hai, không train model lớn, và dùng manual fallback có kiểm soát.

**5 tháng:** là estimate có buffer hợp lý nhất cho V1 nếu bắt đầu từ trạng thái hiện tại, vì repo compatibility, dataset rights và clinician review chưa được chứng minh.

### Hardware

MacBook Pro M1 16 GB phù hợp cho code, UI, JSON/report và geometry nhẹ, nhưng không nên là inference host chính cho CBCT segmentation. DentalSegmentator hiện ghi GPU acceleration không có trên Apple Silicon/macOS và khuyến nghị 32 GB RAM trong tình huống OOM; vì vậy nên có một workstation NVIDIA hoặc GPU server nội bộ được phép xử lý dữ liệu. citeturn930765view2

Không nên mua GPU trước smoke benchmark. Baseline hợp lý cho V1 là NVIDIA 16–24 GB VRAM, 64 GB system RAM và NVMe; cụ thể RTX 4080/4090-class hoặc workstation tương đương tùy availability/budget. Đây là sizing engineering, chưa phải benchmark thực nghiệm ImplantVN. Nếu thuê cloud, chỉ dùng public/synthetic data cho tới khi quyền xử lý dữ liệu, DPA, vị trí lưu trữ và nghĩa vụ chuyển dữ liệu xuyên biên giới được giải quyết theo Luật 91/2025 và Nghị định 356/2025. citeturn699100search5turn699100search6

### Đánh giá cuối cùng

Phạm vi F01–F14 **nghe hợp lý về mặt tích hợp**, và nhiều thành phần cơ sở đã có source hoặc sản phẩm chứng minh rằng từng mảnh bài toán là khả thi. Nhưng hiện **chưa có bằng chứng execution của ImplantVN**, chưa có validation trên hai ca, chưa có license matrix hoàn chỉnh và chưa có catalog/price/reviewer xác nhận. Do đó chưa thể gọi kế hoạch này “ready”, “an toàn”, “có edge” hay “production-grade”.

Điểm nên khóa ngay là: **Slicer-first, một UI; no web dual-stack cho V1; clinician-reviewed manual fallback được phép; LPS canonical + explicit RAS conversion; immutable artifact/provenance; site-level canal/sinus validation; deterministic report; license tách code/weights/data/assets; cloud bị khóa với dữ liệu thật cho tới khi privacy/legal gate pass.** Với các điều kiện đó, 4–5 tháng và khoảng 350–500 triệu VND là mục tiêu có cơ sở hơn 3 tháng/200 triệu; vẫn chỉ cho một prototype end-to-end có đo sai số kỹ thuật, không phải phần mềm được phép dùng để tự ra chỉ định hay phẫu thuật thật. fileciteturn1file4