# TASK_BOARD.md — trạng thái mọi work package (nguồn sự thật, thay `docs/BOARD.md` và `docs/WORK_PACKAGES.md`)

Cập nhật: 06/12/2026 18:40 (sóng 9 KHẨN — vá lỗi hardening, sau merge sóng 8) · Lead. **Chế độ khẩn: Gemini Ultra có thể mất bất cứ lúc nào → đọc `ULTRA_DOWN_RUNBOOK.md`.** Chỉ Lead sửa cột Trạng thái sau khi review. Agent ghi tiến độ vào thư DONE của mình.
Trạng thái: `ready` (giao được ngay) · `blocked` · `in-progress` · `review` · `merged-synth` · `merged-windows` · `merged-realcase`.
Mã I0xx = thư việc chi tiết trong `outputs/agent_mailbox/to_<agent>/`. Prompt để dán vào Antigravity: `ANTIGRAVITY_PROMPTS.md`.

**Luật chung cho mọi WP** (không lặp lại ở từng dòng): làm trong worktree `../implantvn-wt/<ID>` trên nhánh `wp/<ID>` tạo từ `main` mới nhất; chỉ sửa file trong cột "File"; không sửa `tests/contracts/` trừ khi WP là việc viết contract; `python -m pytest -q` toàn bộ phải pass trước khi báo xong; tuân `AGENTS.md` + `ENVIRONMENT.md`; bàn giao = commit trên nhánh + `outputs/agent_mailbox/to_claude/<ID>_DONE.md` (≤15 dòng: file đã sửa, lệnh kiểm, output pytest dòng cuối, bảng đáp án giải tích nếu có hình học, mức kiểm chứng, `TIẾP:`).
**Lead approve khi** đạt tiêu chí nghiệm thu + pytest xanh + đúng phạm vi + không vi phạm luật cứng. **Reject khi** một trong các điều trên sai, hoặc có ngưỡng lâm sàng mặc định, hoặc trả 0/"an toàn" thay cho "không tính được".

Model gợi ý: **Neon (gemini-4-neon-xhigh)** = thuật toán khó, nghiên cứu sâu · **Carbon (gemini-4-carbon-high)** = contract/phantom, SPEC, kiểm · **Hydrogen** (nhanh) = script, UI, boilerplate, debug đơn giản · Orchestrator khi WP có nhiều bước sửa-chạy-sửa.

## 1. Đã xong (không làm lại)
| ID | Việc | Mức | Ghi chú |
|---|---|---|---|
| A1-00 | Ingest DICOM fail-closed | merged-synth | `ivn/geom/dicom_io.py` |
| A1-01 / A1-02 | Case store + đổi tên file gốc | merged-synth 05/12 | ghi chú: `original_name_sha256` chưa có salt (tên ngắn đoán được) → A8-02 |
| A1-03 / A1-04 | Mesh QC + đọc STL/PLY/OBJ (thuần numpy) | merged-synth 05/12 | |
| A2-01 (I009) | Nghiên cứu Slicer API + DentalSegmentator | merged 05/12 | Slicer 5.8 = Python 3.9.10/numpy 1.26.4; 5.10 = 3.12.10/2.0.2; chưa khảo sát 5.12 |
| A2-03 / A2-04 / A2-04b | Phantom xoang + contract + `ivn/sinus.py` (RBH theo mask xương, trục xiên 15°, bắt buộc affine) | merged-synth 05/12 | RBH trùng chức năng với `geometry.axial_height_to_structure` (A4-03) → A2-04c (ASK đã duyệt 06/12) |
| A2-05 | Nghiên cứu pano FDI | merged 05/12 | Lead kiểm 3 trích dẫn: đạt |
| A3-01 (I008) | Nghiên cứu AREG_IOSCBCT | merged 05/12 | |
| A3-02 / A3-03 / A3-03b | Contract + `ivn/reg.py` registration + độ bền | merged-synth 05/12 | 103 test; nhiễu landmark ≤1.5 mm TRE ≤0.017 mm, 0 báo đạt sai. Cấu hình thử ở nhiễu 1 mm dùng drift 1.80 mm (bằng drift của chính đáp án đúng); ngưỡng thật do bác sĩ chốt theo độ lệch chấm landmark đo được |
| A4-00…A4-03 | Hình học + `LabelMap` + crop ROI + thành xương ngoài/trong, clearance chân răng kế cận, chiều cao theo trục | merged-synth 05/12 | |
| A5-01 (I005) | SPEC planner | merged 05/12, Lead chốt làm v0 | |
| A5-02 | Catalog implant + SYNTHETIC | merged-synth 05/12 | |
| A7-01a/b/T/F | Kiểm độc lập + sửa Decision Engine + KB | merged-synth 05/12 | 66 test hardening; người duyệt theo `config/reviewers.json` |
| A7-02 (I016) | Khảo sát đối thủ / tính mới | merged 05/12 | |
| A9-00 | Chi phí (I001), review state machine, report_guard | merged-synth | |
| A9-01 (I007) | SPEC vỏ Slicer | merged 05/12, Lead chốt làm v0 | |
| A9-02 (I011) | JSON schema case + validate | merged-synth 05/12 | |
| A9-03 (I012) | Form chất lượng xương định tính | merged-synth 05/12 | |
| A10-01 / A10-02 / A10-05 | Script Windows, gom log (allowlist + chặn DICOM theo magic), scanner portability, sửa run_poe | merged-synth 05/12 | |
| A7-00 / A8-00 | Decision Engine + Knowledge Base | merged-synth 05/12 | sau A7-01F |
| A2-02 | `ivn/seg_runner.py` (mock) | merged-synth 05/12 | chưa chạy DentalSegmentator thật |
| A5-03 / A5-03b | Mão ảo + khoảng cách có dấu + diện tích tiếp xúc | merged-synth 05/12 | Lead thử 9 phép đặt ngẫu nhiên (khe 1.5 / 0 / −0.8 mm): đúng đáp án |
| A5-04 / A5-04c | Planner (gọi `ivn.geom`/`ivn.sinus`, `ivn/geom/batch.py`); thành xương lấy từ `bone_wall_profile` | merged-synth 06/12 | còn `sinus_lift_mm = length − rbh` tự tính → A7-03c |
| A6-01 / A6-01b | Contract + `ivn/sinus_lift.py` (nâng xoang: dò đáy xoang từng cột, chặn trần/vách, thủng đáy → fail closed) | merged-synth 06/12 | 41 test; còn `_sample_mask_trilinear` riêng (không phải số đo lâm sàng, để sau) |
| A6-02 | Vùng ghép bác sĩ vẽ → occupancy | merged-synth 05/12 | |
| A7-03 / A7-03b | Contract + `ivn/decision/adapter.py` (ImplantPlan → Candidate) | merged-synth 06/12 | còn 2 công thức tự tính (`sinus_lift_mm`, làm tròn đơn vị ghép) → A7-03c |
| A7-04 / A8-01 / A8-02 | `ivn/options.py`, báo cáo kho tri thức, salt theo ca + kho tri thức trong hồ sơ ca | merged-synth 05/12 | |
| A9-08 / A9-08b | Bảng quyết định trong Slicer, kiểm người duyệt qua `_validate_reviewer` | merged-synth 06/12 | đổi đường dẫn reviewers bằng cách gán biến module → A9-08c |
| A10-06 / A10-07 | `scripts/test_py39.py`; `ivn/geom/dicom_write.py` (pydicom 2.4 và ≥3) | merged 06/12 | Lead chạy lại Python 3.9.25 + numpy 1.26.4 + pydicom 2.4.4: xem CURRENT_STATE; Slicer 5.8/5.10 kèm pydicom 2.4.4, KHÔNG kèm matplotlib → A10-08 |
| A10-03 | E2E R46 + R16 (planner → decide → options → kho tri thức → ekb_report → PDF) | merged-synth 06/12 | 3 test, ~22 s trên Mac |
| A3-04 / A3-05 | Contract + `ivn/bite.py` (bite IOS) | merged-synth 06/12 (sóng 6) | FIX chạy bền đa nền tảng; Lead dò 60/60 seed mới trên Linux kèm hoán vị đỉnh, TRE ≤0.118 mm |
| A9-04 | Vỏ Slicer `slicer/ImplantVN/` | merged-synth 05/12 | 23 test ngoài Slicer; chưa nạp thử trong Slicer |
| A9-05 (I017) | SPEC bảng quyết định | merged 05/12, Lead chốt làm v0 | đã có quy tắc cấm nhãn "tốt nhất" |
| A9-06 / A9-07 | PDF tiếng Việt (matplotlib), giải thích LLM qua report_guard | merged-synth 05/12 | matplotlib có sẵn trong Slicer chưa xác minh |
| A2-04c | Một lõi `_trace_axial_bone_height` cho RBH + chiều cao theo trục, bỏ làm tròn (R1), `ivn.sinus.implant_sinus_protrusion_mm` | merged-synth 06/12 (sóng 5) | Lead dò độc lập: slab xiên 0–30°, affine xoay, 135 tia: lệch ≤1 voxel, trùng bit với main cũ; tia ngược fail closed. Mở khóa A7-03c |
| A10-08 | Py3.9/Slicer 5.8: roi_crop float64, requirements/pyproject ≥3.9/numpy≥1.26/pydicom≥2.4, matplotlib lazy, PDF không cắt đôi mã | merged-synth 06/12 (sóng 5) | |
| A9-08c | `_validate_reviewer(..., reviewers_path=)` + `record_review(..., reviewers_path=)`, bỏ gán biến module | merged-synth 06/12 (sóng 5) | KB chưa ghi lại allowlist nào đã dùng → A9-08d |
| A2-06 / A2-06b | Contract + `ivn/pano.py` (cung hàm, pano cong, đánh số FDI) | merged-synth 06/12 (sóng 6) | Lead dò mất R46/R16 với 4 tư thế xoay mới (gồm 180°): đúng răng mất, không lật trái-phải |
| A7-03c | Một định nghĩa nâng xoang (`implant_sinus_protrusion_mm`) + `ivn.cost.graft_units` dùng chung | merged-synth 06/12 (sóng 6) | planner/adapter/cost; discretization = max của các phép đo, None khi không đo được |
| A10-09 | Đọc luồng PDF theo `/Length` trong E2E | merged 06/12 (sóng 6) | |
| A9-08d | KB ghi allowlist người duyệt đã dùng + sha256 | merged-synth 06/12 (sóng 6) | đường dẫn tuyệt đối ngoài cwd/KB còn lộ thư mục người dùng → A9-08e |
| A4-02 | Bộ nhớ `ivn/geom` trên CBCT 10⁸ voxel (EDT low-mem, bỏ bản sao 3D, ndarray trần fail closed) | merged-synth 06/12 (sóng 7) | tracemalloc 400³: mọi hàm < 1/4 float32 toàn volume |
| A10-10 | E2E toàn chuỗi F02 → F07 → planner → decide → options → KB → PDF, R46 + R16 + bite gương fail closed | merged-synth 06/12 (sóng 7) | |
| A9-10 | Bước pano/FDI trong vỏ Slicer (`logic/pano_step.py`) | merged-synth 06/12 (sóng 7) | chưa nạp thử trong Slicer thật (A9-09) |
| A9-08e | KB không ghi đường dẫn tuyệt đối của allowlist | merged-synth 06/12 (sóng 7) | |
| A10-11 / A9-11 | `scripts/run_all_checks.py` + `docs/RUNBOOK_WINDOWS.md`; `scripts/slicer_smoke.py` + `docs/RUNBOOK_SLICER.md` | merged 06/12 (sóng 8) | chờ Huy chạy trên Windows/Slicer |
| A10-12 | Gói Demo V1 `0.1.0-demo`: `scripts/run_demo.py`, `docs/DEMO_V1.md`, `CHANGELOG.md` | merged 06/12 (sóng 8) | R46 + R16 ~30 s |
| A5-05H / A3-06H | Hardening planner/adapter/decide (120 test) và reg/bite (133 test) | merged 06/12 (sóng 8) | 13 xfail strict = 10 lỗi thật → sóng 9 |
| A4-03F / A3-07F / A3-08F | Vá lỗi hardening: width_profile biên FOV + clearance kiểm error_budget; bite `ambiguous_pose` + scale dị hướng/shear; reg độ phủ + chirality 3D + scale dị hướng | merged-synth 06/12 (sóng 9) | 4 lỗi báo đạt sai đã đóng; test reg chậm hơn ~2× |

| **Sóng K (08–09/12; làm theo quy tắc cũ "căn cứ chính là tài liệu khoa học", BSR phần lớn mới ở mức nhận diện L0–L2 — khoảng trống ghi ở `docs/knowledge/README.md` mục "Khoảng trống K1–K14"; từ 10/12 theo mục tiêu mới)** | Mỗi WP: Sonnet R&D + code trên `wp/K*`, audit độc lập Sonnet (probe giải tích), Lead merge; ghi chú 7 câu hỏi ở `docs/knowledge/K*.md` | merged-synth | xem dòng dưới |
| K1 | `ivn/geom/dicom_io.py`: IngestError, multi-frame, list_series/series_uid, MONOCHROME1 chỉ cờ hiển thị, từ chối gantry tilt, skipped_files không PHI; `pipeline.run_case` cấm threshold stand-in mặc định | merged-synth 09/12 | chưa chạy DICOM thật |
| K2 | `ivn/canal.py`: CanalPath Catmull-Rom hướng tâm, đường tâm EDT+Dijkstra từ mask, clearance implant–ống thần kinh bảo thủ | merged-synth 09/12 | chưa nối vào planner/adapter |
| K3 | `ivn/guide.py`: sleeve/lip/drill kit, độ sâu khoan, khoảng hở sleeve–mesh, xuất STL "RESEARCH ONLY" | merged-synth 09/12 | chưa nối mũi khoan ↔ ống thần kinh |
| K4 | `ivn/multi_implant.py`: khoảng cách implant–implant GJK/EPA, góc trục, check cặp với ngưỡng bắt buộc | merged-synth 09/12 | chưa nối vào planner |
| K6 | `ivn/plan_refine.py`: tinh chỉnh pattern search opt-in, cổng an toàn không xấu hơn seed | merged-synth 09/12 | — |
| K7 | `clearance_to_structure`/batch = cận dưới bảo thủ (‖spacing‖ + cận lấy mẫu bề mặt); vá lỗi cũ báo dư tới +0.49 mm | merged-synth 09/12 | giới hạn: đỉnh nhọn (chóp chân răng) chưa bảo thủ; `sinus.py` RBH còn đường đo riêng |
| K8 | `ivn/seg_post.py`: lọc đảo/lấp lỗ/hình thái với `structure_role` (hazard cấm bớt voxel) | merged-synth 09/12 | role do caller tự khai |
| K9 | `ivn/mesh_ops.py`: báo cáo topo, bỏ mảnh nhỏ, Taubin, lấp lỗ nhỏ | merged-synth 09/12 | — |
| K10 | `ivn/safety_link.py`: đo mũi khoan–ống, implant kề vào Decision Engine; thiếu Constraint → DecisionError (vá fail-open) | merged-synth 10/12 | — |
| K11 | `ivn/sinus.py`: cận dưới RBH bảo thủ + cận trên lồi xoang (vá RBH ước lượng dư +0.78 mm) | merged-synth 10/12 | K11b đã nối vào quyết định (merged 10/12, audit 3 vòng PASS) |
| K13 | `ivn/reg_stability.py`: kiểm ổn định registration | merged-synth 10/12 | — |
| K14 | `ivn/report_data.py`: bảng implant/khoan/khoảng cách cận dưới, cảnh báo phân loại theo cấu trúc BSR 0x1405eb930 (L2) | merged-synth 10/12 | công thức độ sâu khoan BSR chưa giải mã |
| **Integrated R&D (từ 10/12, `docs/knowledge/README.md`)** | Nghiên cứu L3 → kiểm chứng độc lập → đối chiếu → giữ/cải tiến/triển khai → benchmark → audit → merge; coverage: `python3 -I ~/Desktop/blue/x/kb/coverage.py report` | | |
| R-A / R-B | Dossier L3 auto-placement (R-A: 19/21 xác nhận, 0 sai) và registration + kiểm an toàn (R-B: 20/23 xác nhận, 1 sai) — `~/Desktop/blue/x/kb/findings/` | xong 10/12 | spline nội suy, nhánh suy biến khoảng cách còn mở |
| K15 | `ivn/vns_refine.py`: VNS opt-in sau K6 (theo R-A đã xác minh); mục tiêu mật độ BSR không áp dụng (F06) | merged-synth 10/12 | audit PASS |
| K16 | Đối chiếu R-B: kiểm an toàn GIỮ (capsule BSR không bảo thủ ở implant song song); `reg_init_triplet.py` + `reg_metrics.py` opt-in | merged-synth 10/12 | chưa nối triplet vào cổng passed |
| K17 | `canal.py` chế độ tái hiện spline BSR (mặc định GIỮ); `mesh_offset.py` SDF lưới | merged-synth 10/12 | — |
| K18 | Thân guide implant opt-in (`guide_body.py`, `guide_hug.py`, `mesh_decimate.py`) theo R-E/R-F đã kiểm chứng; khác BSR: làm trơn tiếp tuyến, dừng max/max | merged-synth 10/12 | audit 2 vòng; thiếu cửa sổ kiểm tra, bậc sleeve, ống 2, trọng số undercut; mesh hở bị từ chối |
| K19 | `reg_crown.py` opt-in: đăng ký theo thân răng (ý tưởng AREG), ngưỡng không lỏng hơn config | merged-synth 10/12 | mặt nạ nửa cung vẫn qua |
| K20 | `fdi_assign.py` opt-in: gán FDI DP min-cost (ý tưởng ToothSeg), mơ hồ → None | merged-synth 10/12 | chưa nối vào pano; tách răng dính cần GPU (Owner) |
| K21 | `margin_line.py`: đường hoàn tất, BSR R-G (Meyer mixed đúng) + port DentCraft | merged-synth 10/12 | oracle Rust chưa chạy |
| K11c | Vá 3 phản ví dụ Codex của K11b (RBH, cận lift, oracle fuzz) | merged-synth 10/12 | độ thừa cao trên mào nghiêng ≥10° |
| K11d/K11e | Giảm độ thừa xoang: chỉ với G không làm được; cận nửa không gian có kiểm (opt-in) giảm mạnh độ thừa nhưng còn 1 ca không bảo thủ mask thấy được (mix 348) | docs merged; code giữ ở `wp/K11e` | chờ Owner: nới G (~1.5 voxel) hay giữ |
| K22 | `nav_export.py` (JSON trung lập) + `insertion.py` (bản đồ undercut, kiểm hướng lắp) theo R-H đã kiểm chứng | merged-synth 10/12 | chưa BVH; chưa tự giao |
| R-C / H-* | Segmentation + đo xương (L3); BSP_CAD.dll + class chưa phân loại; Splint/BSPWorker/XNav/Navident/Mininavident/Launcher + cấu hình archive | in-progress | — |
## 2. Giao được ngay (sóng 9 KHẨN — vá 10 lỗi do hardening sóng 8 tìm ra, không thêm tính năng)

Luật khẩn giữ nguyên: commit từng mốc (`WIP:`), một vòng kiểm chéo (Neon agent khác, không phải người sửa), một vòng sửa, xong là báo merge ngay. Gỡ xfail: mỗi nhánh CHỈ xóa decorator `xfail` của đúng test thuộc lỗi mình (không sửa thân test, không sửa test khác) để hai nhánh cùng file không đụng nhau. Không nới ngưỡng config, không sửa `tests/contracts/`.

| ID | Lỗi phải vá | File được sửa | Agent | Nghiệm thu |
|---|---|---|---|---|
| **A3-07F** | **(nghiêm trọng)** `ivn/bite.py`: (1) mẫu cắn 2 răng hàm (~9–11% cung) khóa nhầm sang cung đối bên, qua mọi cổng với lTRE 73 mm → thêm kiểm mơ hồ: nếu tư thế tốt nhì có điểm gần tư thế tốt nhất nhưng khác xa về vị trí/góc (đối xứng trái-phải) thì `passed=False` lý do `ambiguous_pose`; (2) co giãn dị hướng `(1.03, 0.97, 1)` triệt tiêu trong ước lượng scale vô hướng → ước lượng scale theo 3 trục chính (PCA/ICP affine có ràng buộc), lệch trục nào vượt ngưỡng config thì fail | `ivn/bite.py`; gỡ xfail các test bite trong `tests/hardening/test_reg_bite_hardening.py` | Neon; Neon agent khác kiểm A3-07FR | 7 test bite/aniso hết xfail và đạt; 0 hồi quy contract + 100 seed nhiễu A3-05; thêm test ca 2 răng bên phải/trái đều fail closed hoặc đúng tư thế. **Ưu tiên 1** |
| **A3-08F** | **(nghiêm trọng)** `ivn/reg.py`: (2) IOS 1 răng (~5% cung) khi `reference_tooth_count=None` lọt với TRE 0.97 mm → bắt buộc tỷ lệ phủ tối thiểu từ config (THAM_SO_MO, không mặc định); (3) IOS gương `det=-1` + landmark đồng phẳng ra `det=+1`, TRE 6.3 mm → kiểm chirality bề mặt 3D sau ICP (học cách A3-05 làm trong bite); (4a) co giãn dị hướng lọt → như A3-07F | `ivn/reg.py`, `ivn/reg` config dataclass nếu cần thêm trường bắt buộc (cập nhật mọi chỗ tạo config trong tests/ và scripts/); gỡ xfail test reg trong `tests/hardening/test_reg_bite_hardening.py` | Neon (agent riêng); Neon agent khác kiểm A3-08FR | test reg hết xfail và đạt; 103 test reg cũ + E2E xanh. **Ưu tiên 1** |
| **A4-03F** | `ivn/geom/geometry.py`: `width_profile` thiếu kiểm biên FOV (`inb[lo-1]`/`inb[hi+1]`) → bề rộng cắt cụt + deficit 0.0 thay vì fail closed; `clearance_to_structure` không kiểm `error_budget_mm` (bool/NaN/Inf/âm) | `ivn/geom/geometry.py` (chỉ 2 hàm này + helper kiểm), gỡ 2 xfail tương ứng trong `tests/hardening/test_planner_hardening.py` | Neon (agent thứ 3); Lead kiểm từng dòng | 2 test hết xfail; mọi test geom cũ trùng kết quả |
| **A5-06F** (còn lại duy nhất; Lead đã duyệt ASK, xem `to_hydrogen/A5-06F_ANSWER.md`) | `ivn/decision/adapter.py`: trùng `metric_names` phải raise `AdapterError`; `catalog_ref` không có trong `items_by_catalog_ref` → `(None, None)`. `ivn/planner.py`: `target_bone` rỗng ở GBR → `PlannerError` hoặc `None`, không `0.0`; bỏ `round(..., 6)` góc/offset (luật R1: hàm đo trả float đầy đủ) để planner ↔ adapter cùng quyết định ở biên | `ivn/decision/adapter.py`, `ivn/planner.py`, gỡ 4 xfail tương ứng trong `tests/hardening/test_planner_hardening.py` | Hydrogen; Neon kiểm A5-06FR | 4 test hết xfail; E2E + demo xanh; liệt kê trong DONE mọi test cũ phải sửa vì bỏ làm tròn |

Khi 4 nhánh trên merge: 0 xfail, mốc **Demo V1 `0.1.0-demo` hoàn tất** (Lead đổi version thành `0.1.0` và tag). Sau đó dừng code cho tới khi có kết quả thực địa.

## 3. Việc của Huy (không giao Gemini)
- A10-04: chạy `scripts/workstation_check.py` trên máy trạm Windows.
- A9-09: nạp thử `slicer/ImplantVN/` trong Slicer trên Mac (và Windows nếu được), báo lỗi nạp.
- Chạy `tests/e2e/test_e2e_r46_r16.py` trên máy Windows sau A10-04 (E2E trên máy vận hành).
- Chốt cách đồng bộ Mac → Windows (GitHub private hay zip snapshot).

## 4. Bị chặn (chưa giao)
| ID | Việc | Chặn bởi |
|---|---|---|
| A2-02b | Chạy DentalSegmentator thật | máy trạm (A10-04) |
