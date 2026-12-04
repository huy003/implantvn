# TASK_BOARD.md — trạng thái mọi work package (nguồn sự thật, thay `docs/BOARD.md` và `docs/WORK_PACKAGES.md`)

Cập nhật: 05/12/2026 · Lead. Chỉ Lead sửa cột Trạng thái sau khi review. Agent ghi tiến độ vào thư DONE của mình.
Trạng thái: `ready` (giao được ngay) · `blocked` · `in-progress` · `review` · `merged-synth` · `merged-windows` · `merged-realcase`.
Mã I0xx = thư việc chi tiết trong `outputs/agent_mailbox/to_<agent>/`. Prompt để dán vào Antigravity: `ANTIGRAVITY_PROMPTS.md`.

**Luật chung cho mọi WP** (không lặp lại ở từng dòng): làm trong worktree `../implantvn-wt/<ID>` trên nhánh `wp/<ID>` tạo từ `main` mới nhất; chỉ sửa file trong cột "File"; không sửa `tests/contracts/` trừ khi WP là việc viết contract; `python -m pytest -q` toàn bộ phải pass trước khi báo xong; tuân `AGENTS.md` + `ENVIRONMENT.md`; bàn giao = commit trên nhánh + `outputs/agent_mailbox/to_claude/<ID>_DONE.md` (≤15 dòng: file đã sửa, lệnh kiểm, output pytest dòng cuối, bảng đáp án giải tích nếu có hình học, mức kiểm chứng, `TIẾP:`).
**Lead approve khi** đạt tiêu chí nghiệm thu + pytest xanh + đúng phạm vi + không vi phạm luật cứng. **Reject khi** một trong các điều trên sai, hoặc có ngưỡng lâm sàng mặc định, hoặc trả 0/"an toàn" thay cho "không tính được".

Model gợi ý: **Neon (gemini-4-neon-xhigh)** = thuật toán khó, nghiên cứu sâu · **Carbon (gemini-4-carbon-high)** = contract/phantom, SPEC, kiểm · **Hydrogen** (nhanh) = script, UI, boilerplate, debug đơn giản · Orchestrator khi WP có nhiều bước sửa-chạy-sửa.

## 1. Đã xong (không làm lại)
| ID | Việc | Mức | Ghi chú |
|---|---|---|---|
| A1-00 | Ingest DICOM fail-closed | merged-synth | `ivn/geom/dicom_io.py` |
| A1-01 | Case store (I003) | merged-synth 05/12 | follow-up A1-02 |
| A1-03 | Mesh QC (I002) | merged-synth 05/12 | |
| A4-00 | Clearance, width, deficit, thể tích ghép occupancy | merged-synth | lỗi còn lại → A4-01/02 |
| A9-00 | Chi phí deterministic (I001) | merged-synth 05/12 | |
| A9-0x | review state machine, report_guard | merged-synth | |
| A7-00 / A8-00 | Decision Engine + Knowledge Base | **draft-review** | nháp Lead, chờ A7-01 |

## 2. Giao được ngay hôm nay (không chồng file, không phụ thuộc chưa xong)

| ID (thư) | Nhóm | Mục tiêu | File được sửa | Phụ thuộc | Hợp đồng vào/ra | Repo tham khảo | Agent | Nghiệm thu / test |
|---|---|---|---|---|---|---|---|---|
| **A1-02** | A1 | Nhập file an toàn: đổi tên file gốc thành `<kind><ext>` (hoặc `<kind>_<n><ext>`), không lưu tên gốc vào manifest/audit; cảnh báo tên DICOM bất thường | `ivn/case_store.py`, `tests/test_case_store_extra.py` | — | `register_source(...)` giữ chữ ký; manifest có `original_name_sha256` thay cho tên | — | Hydrogen | File `Nguyen_Van_A_upper.stl` → `raw/ios_upper/ios_upper.stl`, manifest không chứa chuỗi gốc; contract WP-01c vẫn pass |
| **A1-04** | A1 | Đọc mesh STL (ascii/binary), PLY, OBJ thành `(vertices, faces)` mm, rồi gọi `mesh_qc` | `ivn/mesh_io.py` (mới), `tests/test_mesh_io.py` (mới) | — | `load_mesh(path) -> (np.ndarray[N,3] float64, np.ndarray[M,3] int64)`; không tự đổi đơn vị | trimesh (MIT) hoặc tự viết; ghi nhu cầu dependency vào DONE | Hydrogen | Round-trip mesh hộp đã biết ở 3 định dạng; file hỏng → lỗi rõ; Windows path |
| **A2-01** (I009) | A2 | Nghiên cứu Slicer API + DentalSegmentator (gọi từ script, đầu ra label, thời gian CPU) | `docs/research/I009_slicer_api_notes.md` | — | ghi chú có `file:dòng`/URL | github.com/gaudot/SlicerDentalSegmentator | Neon | Lead kiểm ≥3 trích dẫn |
| **A2-03** (I006) | A2 | Phantom xoang + contract chiều cao xương dưới xoang (xfail strict) | `ivn/geom/phantom_sinus.py`, `ivn/sinus.py` (stub), `tests/contracts/test_wp04b_sinus.py` | — | xem thư I006 | — | Carbon | Neon kiểm chéo (I006R) → Lead |
| **A2-05** | A2 | Nghiên cứu pano: phát hiện răng + đánh số FDI, model pretrained, license | `docs/research/A2-05_pano_fdi.md` | — | bảng repo/model/license/đầu ra | ToothSeg (THIRD_PARTY), các repo pano FDI | Neon | Lead kiểm trích dẫn |
| **A3-01** (I008) | A3 | Nghiên cứu AREG_IOSCBCT để port | `docs/research/I008_areg_ioscbct_notes.md` | — | — | DCBIA-OrthoLab/SlicerAutomatedDentalTools | Neon | Lead kiểm |
| **A3-02** (I004) | A3 | Phantom IOS + contract registration (TRE trên landmark giữ lại; gate phản chiếu/scale/đơn vị/ít răng) | `ivn/geom/phantom_ios.py`, `ivn/reg.py` (stub), `tests/contracts/test_wp07_reg.py` | (đọc I008 nếu đã có) | xem thư I004 | Open3D (ICP) để tham khảo | Carbon | Neon kiểm chéo (I004R) → **Lead duyệt trước khi mở A3-03** |
| **A4-01** | A4 | Mask mang lưới: `LabelMap(data, affine)` hoặc tham số `mask_affine` bắt buộc; mọi hàm trong `geometry.py` từ chối affine khác volume; `width_profile` trả `None` (không phải 0.0) khi trục ngoài xương | `ivn/geom/grid.py` (mới), `ivn/geom/geometry.py`, `ivn/geom/pipeline.py`, `tests/geom/test_grid.py` (mới); KHÔNG sửa test cũ trừ chỗ đổi kiểu trả về đã ghi | — | API mới có docstring; giữ tương thích bằng adapter nếu đổi chữ ký | — | Neon (contract `tests/geom/test_grid.py` do Carbon viết trước, cùng worktree, commit riêng) | Test: cùng shape khác affine → `GeometryError`; lệch 0.5 voxel → lỗi; 85 test cũ vẫn pass |
| **A5-01** (I005) | A5 | SPEC planner; đầu ra là `ivn.decision.Candidate` | `docs/specs/WP09_planner_SPEC.md` | — | xem thư I005 | kế hoạch gốc §4.6–4.7 | Carbon | Lead chốt |
| **A5-02** | A5 | Catalog implant: schema JSON (hãng, model, đường kính, chiều dài, loại, platform), loader fail-closed, catalog SYNTHETIC mẫu | `ivn/catalog.py`, `config/catalogs/SYNTHETIC.json`, `tests/test_catalog.py` | — | `load_catalog(path) -> list[CatalogItem]`; trùng mã / thiếu trường / đơn vị lạ → lỗi | — | Hydrogen | Catalog hợp lệ nạp đúng; mỗi lỗi có test |
| **A7-01** (I014R, I014N) | A7 | Kiểm độc lập Decision Engine + Knowledge Base của Lead | thư DONE | — | 6 mục trong thư | — | Carbon và Neon, độc lập | Lead sửa theo lỗi chặn, rồi đổi trạng thái `merged-synth` |
| **A7-02** (I016) | A7 | Khảo sát đối thủ / tính mới | `docs/research/I016_decision_support_landscape.md` | — | bảng có nguồn | — | Neon | Lead kiểm ≥3 nguồn |
| **A9-01** (I007) | A9 | SPEC vỏ Slicer extension | `docs/specs/WP03_slicer_shell_SPEC.md` | — | xem thư I007 | Slicer ScriptedLoadableModule | Carbon | Lead chốt |
| **A9-02** (I011) | A9 | JSON schema case + validate | `ivn/schema/case.schema.json`, `ivn/schema_validate.py`, `tests/test_schema.py` | — | null ≠ 0, round-trip | jsonschema (ghi vào DONE) | Neon | Carbon I011C → Lead |
| **A9-03** (I012) | A9 | Form chất lượng xương định tính | `ivn/bone_quality.py`, `tests/test_bone_quality.py` | — | cấm xuất D1–D4/HU định lượng | — | Hydrogen | Carbon I012C → Lead |
| **A10-01** | A10 | Script Windows: `setup_windows.ps1`, `run_tests_windows.bat`, `collect_logs.py`, `make_snapshot.py` | 4 file đó trong `scripts/`, `tests/test_collect_logs.py`, `.gitignore` (thêm `inbox/`, `logs/`) | — | `collect_logs.py` không bao giờ chép file trong `cases/`, `.dcm`, mesh; có `--dry-run` liệt kê | — | Hydrogen | Test: thư mục có `.dcm` giả → không vào zip; zip có commit hash |
| **A10-02** | A10 | `scripts/check_portability.py`: quét hardcode path, `open()` thiếu encoding, import chỉ-Mac, shell-only trong `ivn/` | `scripts/check_portability.py`, `tests/test_portability.py` | — | exit≠0 khi vi phạm | — | Hydrogen | Chạy trên `main` hiện tại: báo cáo sạch hoặc danh sách vi phạm thật |

Song song tối đa hôm nay: **10 worktree** (mỗi nhóm A1…A10 một agent, chạy các ID của nhóm tuần tự). Không có hai WP đang chạy cùng sửa một file.

## 3. Bị chặn (chưa giao)
| ID | Việc | Chặn bởi |
|---|---|---|
| A2-02 | `ivn/seg_runner.py` chạy DentalSegmentator (CPU/CUDA/MPS theo config, cache theo hash) | A2-01 + `workstation_report.json` để chạy thật (code + mock test làm được sau A2-01) |
| A2-04 | Implement `ivn/sinus.py` | A2-03 qua Lead |
| A3-03 (I013) | Implement registration | A3-02 qua Lead |
| A3-04 | Bite: ghép hàm trên–dưới theo bite scan | A3-03 |
| A4-02 | Crop theo ROI cho EDT/occupancy/planned_augmentation; benchmark 600³ trên 16 GB | A4-01 (cùng file) |
| A4-03 | Mở rộng F05: thành xương ngoài/trong, clearance chân răng kế cận, chiều cao tới ống/đáy xoang theo trục | A4-01 |
| A5-03 | Mão ảo + tiếp xúc tĩnh (signed distance) | A1-04 |
| A5-04 | Implement planner | A5-01 qua Lead, A7-01 |
| A6-01 | `ivn/sinus_lift.py` | A2-03, A4-02 |
| A6-02 | Vùng ghép do bác sĩ vẽ (mesh/ROI → occupancy) | A4-02 |
| A7-03 (I019) | Contract adapter planner → Candidate | A5-01, A7-01 |
| A7-04 | `ivn/options.py`: tập Pareto → phương án qua `ivn.review` | A7-01 |
| A8-01 (I015) | Báo cáo đánh giá từ kho tri thức | A7-01 |
| A8-02 | Nối kho tri thức với hồ sơ ca (`case_id` dạng `IVN-...`, kho nằm `cases/<id>/plan/`) | A7-01, A1-02 |
| A9-04 | Vỏ Slicer extension | A9-01 |
| A9-05 (I017) | SPEC bảng quyết định | A9-01 |
| A9-06 | PDF báo cáo tiếng Việt | A9-02 |
| A9-07 | Giải thích LLM qua `report_guard` | A9-02 |
| A10-03 | E2E trên phantom (`tests/e2e/`) | A3-03, A4-02, A5-04, A7-04 |
| A10-04 | Chạy `workstation_check.py` trên máy trạm | **Huy** (người) |
