# WP16b_decision_panel_SPEC.md — Đặc tả Bảng Quyết định & Hiệu chỉnh Phương án (`slicer/ImplantVN/decision_panel.py`)

> **Mã công việc:** A9-05 / I017 · **WP:** WP-16b (F12 + nối F13 vào Bước 8)  
> **Trạng thái:** Đặc tả thiết kế (SPEC) — chờ Technical Lead chốt để triển khai `slicer/ImplantVN/decision_panel.py` và kết nối `slicer/ImplantVN/ui/step_panels/step8_decision_slot.py` (`A9-04`).  
> **Nền tảng đích:** 3D Slicer ≥ 5.8 (Python ≥ 3.9, Qt 5.15 / PythonQt, Windows x64 máy trạm phòng khám & macOS ARM64 dev).  
> **Tài liệu nguồn & Hợp đồng tham chiếu:** `PROJECT_CONTEXT.md`, `AGENTS.md`, `ENVIRONMENT.md`, `docs/ARCHITECTURE.md`, `docs/specs/WP03_slicer_shell_SPEC.md`, `docs/specs/WP09_planner_SPEC.md`, `docs/research/I009_slicer_api_notes.md`, `ivn/decision/{model,engine,constraints,pareto}.py`, `ivn/knowledge/{corrections,store,evaluation}.py`, `ivn/review.py`, `ivn/cost.py`, `ivn/catalog.py`, `ivn/schema_validate.py`, `outputs/agent_mailbox/to_carbon/{I017,A7-01T}.md`, `outputs/agent_mailbox/to_neon/A7-01F.md`, `outputs/agent_mailbox/DECISIONS.md`.

---

## 1. Phạm vi, Kiến trúc Tách lớp & Nguyên tắc Zero-Logic UI

### 1.1. Vị trí trong Vỏ Extension Slicer (`WP03_slicer_shell_SPEC.md`)

- `slicer/ImplantVN/decision_panel.py` triển khai toàn bộ nội dung Bước 8 (**"So sánh phương án & Chốt kế hoạch"** — `Artifact.id = "approved_plan"`, phụ thuộc `["implant_candidates", "augmentation_plan"]`), được nhúng vào container `slicer/ImplantVN/ui/step_panels/step8_decision_slot.py` (`WP03_slicer_shell_SPEC.md:46,58,156,194-210`).
- **Giới hạn chế độ (`WP03_slicer_shell_SPEC.md:215-224`):** Panel này **CHỈ** hoạt động trong **`Chế độ Bác sĩ` (`clinician`)**. Khi shell chuyển sang **`Chế độ Tư vấn Bệnh nhân` (`patient_consultation`)**, toàn bộ bảng bị loại, vượt rào, form hiệu chỉnh, `flagged_violation_ids` và nút duyệt phải bị ẩn/khóa; màn hình tư vấn chỉ đọc phương án đã `"approved"` qua `ivn.options` và `ivn.cost.present_options`.
- **Hệ tọa độ duy nhất (`AGENTS.md:20`, `WP03_slicer_shell_SPEC.md:13,207-208`):** Mọi dữ liệu hình học `ImplantPlan` (`platform_lps`, `axis_lps`, `apex_lps`) và `plan_deltas` đều dùng hệ **`CBCT_LPS` (mm)**. Chuyển đổi `CBCT_LPS ↔ RAS` cho Slicer MRML **chỉ** thực hiện ở `mrml_bridge.py` (`ivn.frames.lps_to_ras_matrix` / `ras_to_lps_matrix` / `assert_rigid`). **Cấm tuyệt đối** `decision_panel.py` nhân `-1` lên tọa độ hoặc tự xử lý ma trận RAS.
- **Không dùng cho điều trị thật (`PROJECT_CONTEXT.md:22`, `AGENTS.md:4`):** Header panel luôn hiển thị dải nhắc cố định: *"Nguyên mẫu hỗ trợ quyết định nội bộ — không dùng cho quyết định điều trị thật khi chưa kiểm chứng."*

### 1.2. Tách lớp Thuần Python vs Qt Widget (Test được ngoài Slicer)

Theo yêu cầu khả năng kiểm thử ngoài Slicer (`TASK_BOARD.md:47`, `WP03_slicer_shell_SPEC.md:70`), `slicer/ImplantVN/decision_panel.py` phải tách rõ 2 lớp bên trong cùng module (hoặc import lazy phần Qt):

| Thành phần | Phụ thuộc cho phép | Trách nhiệm | Testability |
|---|---|---|---|
| `DecisionPanelPresenter` (cùng `DecisionSlotContext`, `PlanningTimer`, `format_cell_value`, `verify_clinician_identity`) | **Pure Python 3.9+ stdlib** + `ivn.decision.model`, `ivn.knowledge.*`, `ivn.cost`, `ivn.review`. **Không import `slicer`, `qt`, `ctk`, `vtk` ở top-level.** | Giữ state lựa chọn, phân vùng Front 1 / Front 2+ / Rejected, định dạng hiển thị `None`, gọi `plan_deltas`/`changed_fields`/`same_plan`, kiểm tra danh tính từ `config/reviewers.json`, kiểm tra form lý do, quản lý `PlanningTimer`, gọi `KnowledgeBase.record_review` và shell callbacks. | Chạy 100% unit test bằng `pytest` ngoài Slicer trên macOS và Windows. |
| `DecisionPanelWidget` (khởi tạo khi có Qt/Slicer) | `qt`, `ctk` (import bên trong factory/class hoặc `try/except ImportError`), ủy quyền mọi trạng thái và hành động sang `DecisionPanelPresenter`. | Dựng widget Qt 5.15 (`QTableWidget`, `ctkCollapsibleButton`, `QComboBox`, `QPlainTextEdit`, `QDoubleSpinBox`, `QTimer`), nối signal thuần Python (không dùng `qt.Signal`, xem §7.1). | Smoke test thủ công trên 3D Slicer ≥ 5.8 (Windows/macOS). |

### 1.3. Luật Zero-Logic UI (Cấm tuyệt đối trong `decision_panel.py`)

| Việc CẤM tự làm trong UI | Nguồn chuẩn `ivn.*` BẮT BUỘC phải gọi / đọc | Trích dẫn |
|---|---|---|
| Không tự chạy `non_dominated_sort`, không tự tính lại Pareto dominance hay phân lại `fronts` | Đọc trực tiếp `decision_result_dict["fronts"]`, `["dominated_by"]`, `["presented"]` từ `DecisionResult.to_dict()` | `ivn/decision/engine.py:37-41`, `I017.md:10` |
| Không tự đánh giá lại ràng buộc cứng (`Constraint`), không tự nới ngưỡng | Đọc trực tiếp `decision_result_dict["rejected"]` và `DecisionConfig.constraints` (chỉ đọc `Constraint.source` để hiển thị) | `ivn/decision/constraints.py:21-46`, `WP03:329` |
| Không tự tính trọng số, điểm tổng hợp hay gán nhãn "Tốt nhất / Best Option" | Giữ nguyên thứ tự `fronts`, hiển thị disclaimer từ `decision_result_dict["ordering_rule"]` | `ivn/decision/engine.py:3-5,15-16`, `PROJECT_CONTEXT.md:17` |
| Không tự viết công thức `norm(p1-p2)`, `acos(dot(a,b))`, `abs(d1-d2) > 1e-9`, hay logic so khớp `PlanTolerance` | Gọi trực tiếp `ivn.knowledge.corrections.plan_deltas(base, edited)`, `changed_fields(deltas)`, `same_plan(base, edited, tol)` | `ivn/knowledge/corrections.py:35-75` |
| Không tự làm tròn ghép xương `0.5 cm³` hay tính tổng tiền VND | Đọc `metrics["estimated_cost_vnd"]`, `metrics["cost_has_uncertain_components"]`, hoặc gọi `ivn.cost.price_option` / `present_options` khi đã duyệt | `ivn/cost.py:82-187`, `WP09:462-468` |
| Không tự tính khoảng cách clearance / bề rộng xương / HU / D1–D4 trong UI | Gắn cờ `"số đo thuộc phương án gốc"` nếu đã chỉnh 3D; mọi số đo mới phải đi qua `ivn.decision.adapter` ở lớp Logic nếu bác sĩ yêu cầu đo lại | `WP09_planner_SPEC.md:234-235`, `ivn/schema_validate.py:120-170` |
| Không tự ghi thẳng JSONL hay chuyển trạng thái `approved` ngoài quy trình người duyệt | Gọi `KnowledgeBase.record_review(...)` rồi gọi `on_review_committed(...)` nối `ivn.review.ReviewGraph` | `ivn/knowledge/store.py:74-136`, `ivn/review.py:49-60` |

---

## 2. Hợp đồng Dữ liệu Vào/Ra & Kiểm tra Tính nhất quán Đầu vào

### 2.1. Cấu trúc `DecisionSlotContext` (`WP03_slicer_shell_SPEC.md:198-209`)

Shell (`step8_decision_slot.py` / `shell_logic.py`) khởi tạo `DecisionSlotContext` và truyền vào `DecisionPanelPresenter(ctx)`:

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from ivn.decision.model import Candidate, DecisionConfig, ImplantPlan
from ivn.knowledge.corrections import PlanTolerance
from ivn.knowledge.store import KnowledgeBase


@dataclass(frozen=True)
class DecisionSlotContext:
    case_id: str                                # "IVN-..." khớp ^IVN-[A-Z0-9]+(?:-[A-Z0-9]+)*\Z
    site_fdi: int                               # 11..18, 21..28, 31..38, 41..48
    clinician_id: str                           # ID người vận hành hiện tại; xác thực qua config/reviewers.json
    decision_result_dict: dict[str, Any]        # Đầu ra nguyên bản từ DecisionResult.to_dict()
    candidates: Sequence[Candidate]             # Danh sách Candidate tương ứng (ivn.decision.model)
    decision_config: DecisionConfig             # Config có approved_by là chuyên gia
    plan_tolerance: PlanTolerance               # Ngưỡng so khớp có approved_by là chuyên gia
    knowledge_base: KnowledgeBase               # Handle tới kho tri thức JSONL của ca
    proposal_record_id: str                     # record_id đã ghi ở Bước 7 (record_proposal)
    reviewers_config_path: Path                 # Đường dẫn tới config/reviewers.json (pathlib.Path)
    upstream_approved: bool                     # True khi implant_candidates & augmentation_plan đều "approved"
    # Tùy chọn
    price_catalog: Optional[dict[str, Any]] = None
    budget_vnd: Optional[int] = None
    baseline_minutes: Optional[float] = None
    catalog_items: Optional[Sequence[Any]] = None   # Danh mục CatalogItem thật để đổi kích thước/catalog_ref
    # Callbacks MRML của Slicer Shell (CBCT_LPS mm, zero calculation trong UI)
    preview_plan_in_3d: Optional[Callable[[ImplantPlan], None]] = None
    bind_3d_interaction_callback: Optional[
        Callable[[Callable[[tuple[float, float, float], tuple[float, float, float]], None]], None]
    ] = None
    on_review_committed: Optional[Callable[[str, Optional[ImplantPlan]], None]] = None
```

### 2.2. Kiểm tra Nhất quán Khi Nạp Panel (Startup Integrity Gate)

Ngay khi `DecisionPanelPresenter` nhận `ctx`, phải kiểm tra tuần tự và chuyển sang trạng thái **`BLOCKED`** (§7.2) nếu vi phạm bất kỳ điều kiện nào:

1. **Upstream gate (`WP03_slicer_shell_SPEC.md:156`):** `ctx.upstream_approved` phải là `True`.
2. **Mã ca giả danh (`ivn/schema_validate.py:61`, `ivn/knowledge/store.py:29,63`):** `ctx.case_id` khớp `^IVN-[A-Z0-9]+(?:-[A-Z0-9]+)*\Z`, không chứa PII; `ctx.site_fdi` nằm trong `{11..18, 21..28, 31..38, 41..48}`.
3. **Tính toàn vẹn `candidates` ↔ `decision_result_dict`:**
   - Không trùng `c.id` trong `ctx.candidates` (`ivn/decision/engine.py:45-47`).
   - `decision_result_dict` phải đủ các khóa từ `DecisionResult.to_dict()` (`engine_version`, `config_version`, `ordering_rule`, `objectives`, `rejected`, `fronts`, `dominated_by`, `presented`).
   - `decision_result_dict["config_version"] == ctx.decision_config.version`.
   - Danh sách `objectives` trong `decision_result_dict` phải trùng cặp `(metric, sense)` và thứ tự với `ctx.decision_config.objectives`.
   - Mọi ID trong `fronts`, `dominated_by` (cả key và value), `presented`, `rejected` phải tồn tại trong `{c.id for c in ctx.candidates}`; tập `fronts` và `rejected` không được giao nhau; `presented` phải khớp danh sách phẳng `[cid for f in fronts for cid in f]`.
4. **Tính toàn vẹn `KnowledgeBase` & `proposal_record_id`:**
   - Gọi `ctx.knowledge_base.verify()` (`ivn/knowledge/store.py:151-157`).
   - Đọc `records()` tìm `proposal_record_id`: bắt buộc `rec is not None and rec["proposal"] is not None`.
   - Nếu `rec["review"] is not None` → mở panel ở chế độ **Đã chốt (Read-Only Reviewed Mode)**, không cho ghi đè lên bản review cũ (`ivn/knowledge/store.py:90-91`).
5. **Xác thực người duyệt (`config/reviewers.json`):** Kiểm tra `reviewers_config_path` và `ctx.clinician_id` (§4.5). Nếu không hợp lệ → không crash khi xem bảng, nhưng **khóa cứng** nút `"Duyệt (Approve)"` và `"Bác bỏ tất cả (Reject All)"` kèm banner cảnh báo.

---

## 3. Bảng So sánh Phương án & Ba Khu vực Hiển thị Độc lập

### 3.1. Nguyên tắc Trình bày Phi Trọng số & Tuyên bố `ordering_rule`

- **CẤM nhãn "Phương án tốt nhất":** Tuyệt đối **KHÔNG** hiển thị các từ/nhãn `"Best"`, `"Best Option"`, `"Tốt nhất"`, `"Phương án tối ưu"`, `"Khuyên dùng #1"`, `"Top-1"`, biểu tượng vương miện/cúp vàng, hoặc cột điểm tổng hợp/trọng số ở bất kỳ khu vực nào (`PROJECT_CONTEXT.md:17`, `docs/ARCHITECTURE.md:25,31`, `ivn/decision/engine.py:3-5`).
- **Banner `ordering_rule` bắt buộc:** Luôn ghim cố định ngay trên bảng so sánh:
  > **"Thứ tự trình bày tạm thời không dùng trọng số; không có phương án tốt nhất tuyệt đối."**  
  > *(Quy tắc sắp xếp tạm: `ordering_rule` = `{decision_result_dict["ordering_rule"]}` · Engine `{engine_version}` · Config `{config_version}` duyệt bởi `{decision_config.approved_by}`)*
- **Bảo toàn thứ tự từ Engine:** Các hàng trong Section A và Section B phải giữ đúng thứ tự trong `decision_result_dict["fronts"]`. Không tạo cơ chế sắp xếp lại bằng điểm số tự chế.

### 3.2. Quy tắc Hiển thị Giá trị `None` & Số Không Hữu hạn (Fail-Closed Display)

Mọi giá trị từ `Candidate.plan`, `Candidate.metrics` và `plan_deltas` đều đi qua một hàm định dạng chuẩn `format_cell_value(value, unit="")`:

| Giá trị đầu vào | Hiển thị bắt buộc trên UI | Cấm tuyệt đối |
|---|---|---|
| `None` | **`"không tính được"`** | Cấm hiển thị `0`, `0.0`, `"N/A"`, `"-"`, `"—"`, hoặc để ô trống |
| `float` là `NaN`, `+inf`, `-inf` | **`"không tính được"`** | Cấm hiển thị `"nan"`, `"inf"`, `0` |
| `bool` (`True` / `False`) | `"Có"` / `"Không"` (hoặc `"Đạt"` / `"Không đạt"` tùy ngữ cảnh metric `in_catalog`, `collision_*`, `cost_has_uncertain_components`) | Cấm ép thành `1` / `0` |
| `int` (chi phí VND) | Định dạng phân cách nghìn kiểu Việt + đơn vị: vd `22.000.000 VND` | Cấm rút gọn mất dấu trừ/lẻ hoặc tự đổi tỷ giá |
| `float` hữu hạn | Định dạng số gọn theo độ chính xác (vd `2` chữ số thập phân cho mm/deg, `1` cho mm³) + đơn vị tường minh | Cấm bịa thêm đơn vị khác `mm`, `deg`, `mm³`, `VND` |
| `catalog_ref is None` hoặc chuỗi rỗng | **`"không tính được"`** *(tooltip: thiếu mã catalog)* | Cấm hiển thị `""` hoặc bịa tên |
| `graft_volume_mm3 is None` (kể cả khi `graft_type == "none"`) | **`"không tính được"`** *(tooltip nếu `graft_type == "none"`: không chỉ định ghép xương)* | Cấm hiển thị `0` hay `0 mm³` |

### 3.3. Cấu trúc Cột Động của Bảng So sánh

Các cột trong Section A và Section B được sinh hoàn toàn từ dữ liệu cấu hình (`DecisionConfig.objectives`) + các trường hình học cốt lõi của `ImplantPlan`:

1. **Nhóm cột Nhận diện & Thao tác:**
   - `Chọn` (Radio button chọn làm `base_candidate_id`).
   - `ID phương án` (`candidate.id`).
   - `Front` (Section A: `"Pareto (Front 1)"`; Section B: `"Front {k}"`; Section C: `"Bị loại"`).
   - `Bị trội bởi` (**chỉ hiện ở Section B**): `"Bị trội bởi: " + ", ".join(dominated_by[cid])`.
   - `Lý do bị loại & Nguồn` (**chỉ hiện ở Section C**): toàn bộ chuỗi trong `result.rejected[cid]` kèm `Constraint.source` tương ứng.
   - `Cờ vi phạm` (**chỉ bật ở Section A & Section B**): Checkbox đưa `cid` vào `flagged_violation_ids` (§5.1). Ở Section C hiển thị `"Đã bị engine loại"` (không tích được vì `store.py:95-97` chỉ nhận ID trong `presented`).

2. **Nhóm cột Hình học Kế hoạch (`Candidate.plan: ImplantPlan`, `ivn/decision/model.py:30-40`):**
   - `Đường kính (mm)` (`plan.diameter_mm`)
   - `Chiều dài (mm)` (`plan.length_mm`)
   - `Loại implant` (`plan.implant_kind`)
   - `Mã catalog` (`plan.catalog_ref`)
   - `Loại ghép` (`plan.graft_type` — hiển thị nhãn tiếng Việt + mã gốc, vd `"Không ghép (none)"`, `"Ghép xương (gbr)"`, `"Nâng xoang kín (sinus_lift_crestal)"`, `"Nâng xoang hở (sinus_lift_lateral)"`)
   - `Thể tích ghép (mm³)` (`plan.graft_volume_mm3`)

3. **Nhóm cột Mục tiêu Động (sinh từ `DecisionConfig.objectives` theo đúng thứ tự config):**
   - Với mỗi `obj` in `decision_config.objectives`:
     - Tiêu đề cột: `{label_vi} [{unit}]\n({sense_arrow} · {obj.metric})` trong đó `sense_arrow` là `"↓ Nhỏ hơn tốt hơn"` nếu `obj.sense == "min"` hoặc `"↑ Lớn hơn tốt hơn"` nếu `obj.sense == "max"`.
     - Ô dữ liệu: `format_cell_value(candidate.metrics.get(obj.metric), unit)`.
     - Nếu `obj.metric == "estimated_cost_vnd"` và `candidate.metrics.get("cost_has_uncertain_components") is True`, kèm huy hiệu cảnh báo `"⚠ Ước lượng (làm tròn 0,5 cm³)"` (`ivn/cost.py:134,147`).

4. **Nhóm cột Chỉ số Ràng buộc Tham khảo (tùy chọn bật/tắt bằng nút `"Hiện thêm số đo ràng buộc"`):**
   - Tự động liệt kê các `c.metric` trong `decision_config.constraints` chưa có mặt trong `objectives` (vd `clearance_canal_mm`, `clearance_canal_effective_mm`, `clearance_sinus_mm`, `min_bone_wall_mm`, `in_catalog`, `discretization_uncertainty_mm`) kèm đơn vị chuẩn và tooltip hiển thị `error_budget_mm` / `discretization_uncertainty_mm`.

#### Bảng Tra cứu Nhãn & Đơn vị Chuẩn cho Metric (`WP09_planner_SPEC.md:318-346` & `test_de01`)

| Khóa `metric` chuẩn | Nhãn tiếng Việt gợi ý | Đơn vị (`unit`) |
|---|---|---|
| `clearance_canal_mm`, `clearance_canal_effective_mm`, `clearance_ian_mm` | Khoảng cách ống thần kinh | `mm` |
| `clearance_sinus_mm`, `clearance_sinus_effective_mm` | Khoảng cách đáy xoang | `mm` |
| `clearance_root_mm`, `clearance_root_effective_mm` | Khoảng cách chân răng kề | `mm` |
| `residual_bone_height_mm` | Chiều cao xương dưới xoang | `mm` |
| `buccal_wall_mm`, `lingual_wall_mm`, `min_bone_wall_mm`, `min_bone_wall_effective_mm` | Thành xương (ngoài/trong/min) | `mm` |
| `min_ridge_width_mm`, `max_width_deficit_mm` | Bề rộng sống hàm / thiếu hụt | `mm` |
| `platform_offset_mm`, `sinus_lift_mm`, `prosthetic_space_mm`, `discretization_uncertainty_mm` | Độ dời / nâng xoang / khoảng phục hình / sai số | `mm` |
| `prosthetic_angle_deg`, `prosthetic_axis_dev_deg` | Góc lệch trục phục hình | `deg` |
| `planned_graft_volume_mm3` | Thể tích ghép dự kiến | `mm³` |
| `estimated_cost_vnd` | Chi phí ước tính | `VND` |
| `cost_mvnd` *(chỉ fixture synthetic DE-01)* | Chi phí (triệu VND) | `triệu VND` |
| `bone_containment_ratio` | Tỷ lệ ngập trong xương | `tỷ lệ [0–1]` |
| `intervention_level`, `invasiveness` | Mức can thiệp phẫu thuật | `bậc` |
| `collision_canal`, `collision_sinus`, `collision_root`, `in_catalog`, `cost_has_uncertain_components` | Cờ trạng thái boolean | `bool` |
| *(Bất kỳ metric lạ khác từ `DecisionConfig`)* | Dùng `obj.label or obj.metric` | Suy hậu tố (`_mm`→`mm`, `_deg`→`deg`, `_mm3`→`mm³`, `_vnd`→`VND`) hoặc `""` |

### 3.4. Ba Khu vực Hiển thị Tách biệt

1. **Khu vực A — Tập Pareto (`Pareto Front — Front 1`):**
   - Nguồn: `decision_result_dict["fronts"][0]` (nếu `fronts` không rỗng).
   - Mặc định **MỞ RỘNG** khi vào Bước 8.
   - Chứa banner `ordering_rule` và bảng so sánh các phương án không bị trội. Không phương án nào được tô sáng như "phương án khuyến nghị duy nhất".
   - Khi click chọn một hàng → gán `base_candidate_id`, dựng bản sao `edited_plan = candidate.plan`, gọi `preview_plan_in_3d(edited_plan)` (`WP03_slicer_shell_SPEC.md:207`).

2. **Khu vực B — Phương án bị trội (`Dominated Options — Front 2+`):**
   - Nguồn: hợp các danh sách `decision_result_dict["fronts"][1:]`.
   - Mặc định **THU GỌN** (`ctk.ctkCollapsibleButton.collapsed = True` với tiêu đề `"Khu vực B — Phương án bị trội (Front 2+: {N} phương án) — Nhấn để mở rộng"`). Nếu `N == 0`, hiển thị dòng xám `"Không có phương án bị trội (tất cả phương án hợp lệ đều nằm trong Front 1)"`.
   - Mỗi hàng hiển thị rõ ràng cột **`"Bị trội bởi: <id1>, <id2>, ..."`** lấy từ `decision_result_dict["dominated_by"][cid]`. Hover/click vào `<id>` ở cột này làm nổi bật nhanh phương án trội hơn tương ứng ở Front trên để bác sĩ đối chiếu lý do bị trội.
   - Bác sĩ được phép chọn một phương án Front 2+ làm phương án gốc (không cần `_override` vì đã đạt mọi ràng buộc cứng).

3. **Khu vực C — Phương án bị loại (`Rejected Options`):**
   - Nguồn: `decision_result_dict["rejected"]`.
   - Luôn tách biệt trực quan bằng khung viền đỏ/hổ phách nhạt ở phía dưới (hoặc tab/panel riêng có đếm số lượng `"Khu vực C — Phương án bị loại ({M} phương án)"`).
   - Mỗi hàng hiển thị chính xác toàn bộ danh sách chuỗi từ `result.rejected[cid]` (ví dụ: `"C-IAN: clearance_canal_mm=1.0 vi phạm >= 2.0"` hoặc `"C-IAN: không tính được clearance_canal_mm"`) cùng nguồn ngưỡng `Constraint.source` từ `decision_config.constraints`.
   - Bác sĩ được phép bấm **"Xem 3D"** (gọi `preview_plan_in_3d`) để quan sát chỗ va chạm/thiếu xương trên lát cắt MPR.
   - **Cơ chế Vượt rào có kiểm soát (`Override`):** Nút **`"Chọn vượt rào (Override)"`** đặt trên từng dòng bị loại. Khi chọn:
     - Gán `base_candidate_id = cid`, bật cờ nội bộ `override_of_rejected = True`.
     - Hiển thị banner cảnh báo đỏ: *"CẢNH BÁO LÂM SÀNG: Phương án này đã bị loại vì vi phạm ràng buộc cứng hoặc thiếu chỉ số. Để phê duyệt, bắt buộc nhập mã lý do và giải thích `_override`."*
     - Khóa cứng nút `"Duyệt (Approve)"` cho tới khi trường lý do đặc biệt **`"_override"`** có `code in REASON_CODES` và `text` khác rỗng (`ivn/knowledge/store.py:111-114`).

---

## 4. Luồng Chọn Phương án, Hiệu chỉnh 3D/Inspector & Delta Trực tiếp

### 4.1. Chu trình Hiệu chỉnh Phương án (`CBCT_LPS` mm)

1. **Chọn phương án gốc:** Bác sĩ chọn `base_candidate_id` từ Khu vực A, B, hoặc (qua Override) Khu vực C. Panel lưu `base_plan = candidate.plan` (bất biến) và khởi tạo `edited_plan = base_plan`.
2. **Hiệu chỉnh từ 3D View / Oblique MPR:**
   - Khi khởi tạo Bước 8, panel đăng ký callback qua `ctx.bind_3d_interaction_callback(presenter.on_pose_changed_lps)`.
   - Khi bác sĩ kéo điểm platform hoặc xoay trục trụ trên khung 3D/MPR, `mrml_bridge.py` đổi ma trận handle từ `RAS` → `CBCT_LPS` qua `ivn.frames.ras_to_lps_matrix` + `assert_rigid` rồi gọi `on_pose_changed_lps(new_platform_lps, new_axis_lps)` (`WP03_slicer_shell_SPEC.md:208`).
   - `presenter.on_pose_changed_lps` tạo `ImplantPlan` mới giữ nguyên `diameter_mm`, `length_mm`, `implant_kind`, `graft_type`, `graft_volume_mm3`, `catalog_ref` (tận dụng `ImplantPlan.__post_init__` tại `ivn/decision/model.py:41-53` để kiểm tra `axis_lps` hữu hạn không suy biến và chuẩn hóa vector đơn vị).
   - **Cảnh báo độ chính xác dấu phẩy động (`I014N_DONE.md:7`, `A7-01T.md:15`):** Không làm tròn `platform_lps` hay `axis_lps` về 1–2 chữ số thập phân trước khi gán lại vào `ImplantPlan` (chỉ làm tròn khi hiển thị chữ trên nhãn UI), tránh tạo ra sai lệch giả `> 1e-9` khiến kế hoạch chưa sửa bị nhận nhầm thành `"edited"`.
3. **Hiệu chỉnh trong Inspector Panel:**
   - Cho phép chọn lại mẫu từ `ctx.catalog_items` (đồng bộ đồng thời `catalog_ref`, `implant_kind`, `diameter_mm`, `length_mm`), hoặc chỉnh từng trường: `diameter_mm`, `length_mm`, `implant_kind`, `catalog_ref`, `graft_type`, `graft_volume_mm3`.
   - Ràng buộc nhất quán với `ImplantPlan.__post_init__` (`ivn/decision/model.py:52-53`): nếu bác sĩ chuyển `graft_type` về `"none"`, UI tự đặt `graft_volume_mm3 = None` (hiển thị `"không tính được"`). Nếu chuyển sang `"gbr"` / `"sinus_lift_*"` mà chưa có số đo thể tích mới từ Bước 7 → giữ `graft_volume_mm3 = None` (hoặc nhận giá trị đo từ `planned_augmentation` ở Bước 7; không tự bịa `0.0`).
   - Mọi thay đổi ở inspector lập tức gọi `ctx.preview_plan_in_3d(edited_plan)` để đồng bộ hình trụ 3D và 3 mặt cắt trực giao `reslice.py`.
   - Nút **`"Khôi phục phương án gốc (Reset Edits)"`** đặt lại `edited_plan = base_plan` và xóa bảng delta.
4. **Cảnh báo số đo gốc đã lỗi thời khi đang hiệu chỉnh:**
   - Ngay khi `edited_plan != base_plan`, hiển thị dải nhắc màu hổ phách: *"Bạn đang hiệu chỉnh thông số/vị trí so với phương án gốc `{base_candidate_id}`. Các chỉ số clearance/thành xương/chi phí trong bảng là của phương án gốc và KHÔNG tự động cập nhật trong UI."* (Nếu shell chạy đo lại qua `ivn.decision.adapter.build_candidate`, nạp kết quả đo mới thay vì UI tự tính).

### 4.2. Bảng Delta Trực tiếp (`plan_deltas` & `changed_fields`)

Mỗi khi `base_plan` hoặc `edited_plan` thay đổi, `DecisionPanelPresenter` gọi **duy nhất** các hàm từ `ivn.knowledge.corrections` (`ivn/knowledge/corrections.py:41-75`):

```python
deltas = plan_deltas(base_plan, edited_plan)
changed = changed_fields(deltas)
within_tol = same_plan(base_plan, edited_plan, ctx.plan_tolerance)
```

Bảng Delta Trực tiếp hiển thị rõ hai lớp thông tin:

1. **Bảng giá trị độ lệch (`deltas`) và giá trị Trước → Sau:**
   - `platform_shift_mm`: `{val:.2f} mm` (độ dời tâm platform)
   - `apex_shift_mm`: `{val:.2f} mm` (độ dời tâm apex)
   - `axis_angle_deg`: `{val:.2f} deg` (góc xoay trục)
   - `diameter_mm`: `{val:+.2f} mm` (`{base.diameter_mm} → {edited.diameter_mm} mm`)
   - `length_mm`: `{val:+.2f} mm` (`{base.length_mm} → {edited.length_mm} mm`)
   - `implant_kind_changed`: `"{base.implant_kind} → {edited.implant_kind}"`
   - `catalog_ref`: hiển thị rõ `"{format_cell_value(base.catalog_ref)} → {format_cell_value(edited.catalog_ref)}"`
   - `graft_type_changed`: `"{base.graft_type} → {edited.graft_type}"`
   - `graft_volume_mm3`: hiển thị `"{format_cell_value(base.graft_volume_mm3, 'mm³')} → {format_cell_value(edited.graft_volume_mm3, 'mm³')}"` kèm delta `format_cell_value(deltas.get("graft_volume_mm3"), "mm³")` (lưu ý: nếu một bên `None` và bên kia là số thực, hiển thị rõ `"Chuyển trạng thái None ↔ số"`).
2. **Huy hiệu tham khảo `PlanTolerance` (`same_plan`):**
   - Hiển thị `"Trong ngưỡng PlanTolerance (duyệt bởi {tol.approved_by})"` hoặc `"Vượt ngưỡng PlanTolerance"`.
   - **Quy tắc quan trọng:** `same_plan(...) == True` **KHÔNG** miễn nhập lý do. `KnowledgeBase.record_review` dùng `changed_fields(deltas)` kiểm tra chính xác khác `0` (`abs(v) > 1e-9` hoặc đổi loại, `ivn/knowledge/corrections.py:58-67`, `tests/contracts/test_de02_knowledge_base.py:153-156`). Do đó bất kỳ mục nào xuất hiện trong `changed` đều bắt buộc nhập lý do.
3. **Đồng bộ hóa với `A7-01F` (`catalog_ref` & `graft_volume_mm3` `None ↔ float`):**
   - Theo `outputs/agent_mailbox/to_carbon/A7-01T.md:15` và `to_neon/A7-01F.md:6`, đợt sửa `A7-01F` bổ sung vào `plan_deltas` / `changed_fields` việc phát hiện thay đổi `catalog_ref` và chuyển đổi `graft_volume_mm3` giữa `None ↔ float`.
   - UI **KHÔNG** tự viết hàm diff riêng cho 2 trường này; thay vào đó, UI **sinh động form lý do theo đúng danh sách trả về từ `changed_fields(deltas)`** và cung cấp nhãn tiếng Việt sẵn cho cả các khóa hiện tại (`platform_shift_mm`, `apex_shift_mm`, `axis_angle_deg`, `diameter_mm`, `length_mm`, `implant_kind_changed`, `graft_type_changed`, `graft_volume_mm3`) lẫn khóa do `A7-01F` trả về cho `catalog_ref` / `graft_volume_mm3_changed`. Khi `A7-01F` được merge, panel tự động bắt buộc lý do cho cả `catalog_ref` và `graft_volume_mm3` (`None ↔ float`) mà không sửa lại logic UI.

### 4.3. Form Lý do Bắt buộc cho Từng Mục Thay đổi (`REASON_CODES`)

Với mỗi khóa `field_key` trong `changed = changed_fields(deltas)` (cộng thêm `"_override"` nếu `override_of_rejected == True`):

- **Cấu trúc mỗi hàng lý do:**
  1. Tên mục thay đổi + giá trị delta hiện tại (ví dụ: `platform_shift_mm (+1.00 mm)` hoặc `_override (Vượt rào phương án bị loại)`).
  2. ComboBox **Mã lý do** nạp nguyên danh sách `ivn.knowledge.corrections.REASON_CODES` (`ivn/knowledge/corrections.py:15-16`), kèm nhãn tiếng Việt diễn giải nhưng lưu giá trị đúng mã ASCII gốc:
     - `""` — *(Mặc định ban đầu: `"-- Chọn mã lý do --"`, KHÔNG được chọn sẵn `"other"` để tránh bấm nhầm)*
     - `"bone_volume"` — Thiếu/thừa thể tích xương
     - `"anatomy_clearance"` — Khoảng an toàn ống thần kinh / xoang / chân răng
     - `"prosthetic_axis"` — Trục / vị trí phục hình
     - `"soft_tissue"` — Mô mềm / lợi sừng hóa / thẩm mỹ
     - `"implant_stock"` — Tồn kho / sẵn có hãng trụ tại phòng khám
     - `"patient_preference"` — Nguyện vọng bệnh nhân (sau tư vấn)
     - `"cost"` — Chi phí điều trị
     - `"surgeon_experience"` — Kinh nghiệm / đánh giá lâm sàng của bác sĩ
     - `"measurement_error"` — Sai số đo / phân đoạn ở bước trước
     - `"other"` — Lý do chuyên môn khác (ghi rõ)
  3. Ô nhập **Giải thích chi tiết** (`QPlainTextEdit` / `QLineEdit`, tiếng Việt UTF-8 hoặc tiếng Anh).
- **Kiểm tra hợp lệ fail-closed (trước khi bật nút `"Duyệt"` và khớp `ivn/knowledge/store.py:98-100`):**
  - `code` phải thuộc `REASON_CODES` (không chấp nhận `None` hay chuỗi rỗng `""`).
  - `text` phải là `str`, **không được là `None`**, và `text.strip() != ""` (chặn lỗi `text=None -> "None"` nêu tại `A7-01T.md:15`).
  - Lưu ý chống mất dữ liệu khi kéo 3D: nếu bác sĩ đang gõ giải thích cho `platform_shift_mm` rồi kéo nhẹ thêm 0.2 mm trên 3D, UI giữ nguyên các cặp `(code, text)` đã nhập cho các khóa còn nằm trong `changed`, chỉ thêm hàng mới hoặc bỏ hàng không còn thay đổi.

### 4.4. Xác định `verdict` & Hành động nút `"Duyệt (Approve)"`

- Nếu `changed == []`: `verdict = "accepted"` (chỉ cần `"_override"` nếu chọn từ Khu vực C).
- Nếu `len(changed) > 0`: `verdict = "edited"` (bắt buộc đủ `(code, text)` cho mọi khóa trong `changed`, cộng `"_override"` nếu chọn từ Khu vực C).
- **Điều kiện BẬT nút `"Duyệt (Approve)"` (tất cả phải đồng thời `True`):**
  1. `ctx.upstream_approved is True` và panel không ở trạng thái `BLOCKED` hoặc Read-Only Reviewed.
  2. Danh tính bác sĩ `ctx.clinician_id` đã qua cổng xác thực `verify_clinician_identity(...)` (§4.5).
  3. Đã chọn `base_candidate_id` hợp lệ và có `edited_plan` hợp lệ (`ImplantPlan`).
  4. Nếu `base_candidate_id in rejected`: khóa `"_override"` hợp lệ trong `reasons`.
  5. Mọi khóa trong `changed_fields(deltas)` đều có `(code in REASON_CODES, non-empty text)` hợp lệ trong `reasons`.
  6. Nếu bác sĩ nhập `baseline_minutes` thì phải là số thực hữu hạn `> 0`; `planning_minutes` (nếu timer đã chạy) phải hữu hạn `> 0` (§6).
- **Khi bác sĩ bấm `"Duyệt (Approve)"`:**
  1. Dừng timer (nếu đang chạy) và chốt `planning_minutes` (§6).
  2. Gọi `ctx.knowledge_base.record_review(ctx.proposal_record_id, reviewer=ctx.clinician_id, verdict=verdict, base_candidate_id=base_candidate_id, approved_plan=edited_plan, reasons=reasons, flagged_violation_ids=flagged_ids, planning_minutes=planning_minutes, baseline_minutes=baseline_minutes)`.
  3. **Chỉ khi `record_review(...)` thành công không ném `KnowledgeError`** mới gọi `ctx.on_review_committed(verdict, edited_plan)` để `shell_logic.py` chuyển `ReviewGraph` (`approved_plan`: `draft_ai/edited_by_clinician → under_review → approved`, `ivn/review.py:49-60`) và mở khóa Bước 9. Nếu `record_review` lỗi → dừng ngay, giữ Bước 8 chưa duyệt, hiển thị lỗi fail-closed (§7.2).

### 4.5. Cổng Xác thực Danh tính Bác sĩ (`config/reviewers.json` & `ivn.review`)

Theo `DECISIONS.md:33`, `A7-01T.md:21`, `A7-01F.md:6`, `ivn/decision/model.py:24-26`, `ivn/knowledge/store.py:83-84` và `ivn/review.py:57-58`:

1. **`config/reviewers.json` là allowlist bắt buộc:**
   - Đọc file qua `ctx.reviewers_config_path` bằng `encoding="utf-8"`.
   - Chấp nhận định dạng JSON mảng chuỗi (`["SYNTHETIC-REVIEWER-1", "bs-nguyen"]`) hoặc object có khóa `"reviewers"` (hoặc mỗi phần tử là dict có `"id"`), chuẩn hóa thành tập ID chuỗi sạch khác rỗng.
   - Bất kỳ phần tử nào là danh tính AI/agent đều bị loại khỏi allowlist hợp lệ; nếu file thiếu, JSON lỗi, hoặc không có reviewer hợp lệ nào → `verify_clinician_identity` trả `False` (fail closed).
2. **Kiểm tra hai lớp (Allowlist + AI Blocklist):**
   - Lớp 1 (Allowlist): `clinician_id.strip()` phải nằm trong tập ID hợp lệ đọc từ `config/reviewers.json`.
   - Lớp 2 (Chặn AI/Agent): từ chối mọi ID khớp `ivn.decision.model._is_ai(clinician_id)` hoặc chứa/bắt đầu bằng token AI (`"ai"`, `"agent"`, `"subagent"`, `"claude"`, `"gemini"`, `"gpt"`, `"chatgpt"`, `"openai"`, `"anthropic"`, `"antigravity"`, `"system"`, `"llm"`, `"bot"`, `"auto"`, `"automated"` — đồng bộ `ivn/schema_validate.py:176-200`, `A7-01T.md:13`).
3. **Chặn tầng `ivn.review`:** `decision_panel.py` luôn truyền `ctx.clinician_id` đã xác thực qua `on_review_committed` xuống `ReviewGraph.transition("approved_plan", "approved", by=ctx.clinician_id)` (`ivn/review.py:57-58`), không bao giờ truyền `"system"` hay `"ai"`.

---

## 5. Đánh dấu Vi phạm Ràng buộc & Luồng "Bác bỏ tất cả (Reject All)"

### 5.1. Gắn cờ Vi phạm Chuyên môn (`flagged_violation_ids`)

- **Phạm vi hợp lệ (`ivn/knowledge/store.py:95-97`):** `KnowledgeBase.record_review` từ chối bất kỳ ID nào không nằm trong `result.presented`. Do đó checkbox **"Gắn cờ vi phạm ràng buộc"** chỉ hiển thị cho các hàng thuộc **Khu vực A (Front 1)** và **Khu vực B (Front 2+)**.
- **Chống trùng lặp (`A7-01T.md:18`, `I014N_DONE.md:10`):**
  - Lưu trạng thái nội bộ dưới dạng tập hợp không trùng (`dict.fromkeys(...)` bảo toàn thứ tự xuất hiện trong `presented`), xuất ra `tuple[str, ...]` với `len(ids) == len(set(ids))` để bảo đảm chỉ số `constraint_violation_rate` trong `ivn/knowledge/evaluation.py:47-52` luôn nằm trong `[0.0, 1.0]`.
- Bác sĩ có thể gắn cờ 0, 1 hoặc nhiều phương án trong `presented` dù sau đó chọn `"accepted"`, `"edited"`, hay `"rejected_all"`.

### 5.2. Luồng `"Bác bỏ tất cả (Reject All)"`

1. **Kích hoạt:** Nút **`"Bác bỏ tất cả (Reject All)"`** nằm ở khu vực chốt quyết định (khả dụng ngay cả khi `result.no_feasible == True`, miễn `verify_clinician_identity(...) == True`).
2. **Form bắt buộc cho `rejected_all`:**
   - Bắt buộc nhập lý do tổng **`"_overall"`**: `code in REASON_CODES` (mặc định chưa chọn) + `text` tiếng Việt/Anh không rỗng (`ivn/knowledge/store.py:103-105`).
   - **Tùy chọn Phương án tự nhập thủ công (`custom_plan`):** Theo `ivn/knowledge/store.py:132` và `ivn/knowledge/evaluation.py:31` (`agreement_at_k` tính cả `"rejected_all có kế hoạch riêng"`), panel cung cấp checkbox `"Kèm phương án thủ công do bác sĩ tự nhập"` (mặc định tắt → `approved_plan = None`):
     - Nếu tắt: `approved_plan = None`.
     - Nếu bật: cho phép bác sĩ nhập/chỉnh `ImplantPlan` (bắt buộc có `catalog_ref` hợp lệ từ catalog, `diameter_mm > 0`, `length_mm > 0`, pose `CBCT_LPS`, `graft_type` và `graft_volume_mm3` nhất quán) và xem trước 3D. Lưu ý: `base_candidate_id` vẫn **bắt buộc là `None`** theo `ivn/knowledge/store.py:106-107`.
3. **Ghi kho & Chuyển trạng thái `ReviewGraph`:**
   - Gọi `ctx.knowledge_base.record_review(ctx.proposal_record_id, reviewer=ctx.clinician_id, verdict="rejected_all", base_candidate_id=None, approved_plan=custom_plan_or_none, reasons={"_overall": overall_reason}, flagged_violation_ids=flagged_ids, planning_minutes=planning_minutes, baseline_minutes=baseline_minutes)`.
   - Nếu `record_review` thành công, gọi `ctx.on_review_committed("rejected_all", custom_plan_or_none)`:
     - Theo `WP03_slicer_shell_SPEC.md:156,209`: khi `verdict == "rejected_all"` và `approved_plan is None`, artifact `approved_plan` chuyển sang `"rejected"` (`ReviewGraph.transition("approved_plan", "rejected", by=ctx.clinician_id)`), **Bước 9 (`report_bundle`) tiếp tục bị khóa** và bác sĩ được hướng dẫn quay lại Bước 7 (điều chỉnh `TargetBone` / chỉ định ghép / ngưỡng tìm kiếm) để tạo đề xuất mới.
     - *(Ghi chú tích hợp với `WP03:209`:)* Hiện `WP03_slicer_shell_SPEC.md:209` quy định chỉ mở khóa Bước 9 khi `verdict != "rejected_all" and approved_plan is not None`. Vì vậy nếu bác sĩ chọn `rejected_all` kèm `custom_plan`, panel vẫn lưu đủ `approved_plan=custom_plan` vào `KnowledgeBase` nhưng shell **giữ Bước 9 khóa** (chờ quy trình đo/duyệt lại `custom_plan` qua `ivn.decision.adapter` + `ivn.review`) trừ khi Lead cập nhật luật mở Bước 9 ở `WP03`.

---

## 6. Đồng hồ Thời gian Lập kế hoạch (`PlanningTimer`)

Dùng phục vụ chỉ số `planning_time` trong `ivn/knowledge/evaluation.py:75-82` và ràng buộc dữ liệu tại `ivn/knowledge/store.py:126-128`.

### 6.1. Máy trạng thái & Điều khiển

- **Đồng hồ nguồn:** Dùng `time.monotonic()` (tránh sai lệch nếu đồng hồ hệ thống đổi múi giờ/NTP), kết hợp timestamp UTC ISO-8601 chỉ cho log audit phiên.
- **Trạng thái:** `IDLE` → `RUNNING` ↔ `PAUSED` → `STOPPED` (và `RESET` quay về `IDLE` có ghi audit).
- **Nút điều khiển trên thanh Timer:**
  - `Bắt đầu / Tiếp tục` (`Start / Resume`) — tự động kích hoạt khi bác sĩ mở Bước 8 ở trạng thái chưa chốt (hoặc cho phép bật/tắt auto-start trong cấu hình phiên).
  - `Tạm dừng` (`Pause`) — đóng băng thời gian tích lũy khi bác sĩ trao đổi ngoài hoặc chờ hội chẩn.
  - `Kết thúc` (`Stop`) — chốt thời gian hiện tại (cũng tự động kích hoạt khi bấm `"Duyệt"` hoặc `"Bác bỏ tất cả"` nếu timer đang `RUNNING`).
  - `Đặt lại` (`Reset`) — yêu cầu xác nhận nếu `elapsed_seconds > 0`, đưa đồng hồ về `0` và **bắt buộc ghi một dòng vào `timer_audit_log`** (`action="reset"`, `previous_seconds`, `actor=clinician_id`, `utc_time`).
- **Cập nhật UI:** `qt.QTimer` chu kỳ `1000 ms` chỉ để cập nhật nhãn `MM:SS` và tooltip lịch sử `Pause/Reset`; không đọc/ghi MRML hay file đĩa trong tick timer.

### 6.2. Ràng buộc Xuất Giá trị (`planning_minutes`, `baseline_minutes`)

| Tham số truyền `record_review` | Điều kiện hợp lệ | Xử lý Fail-Closed |
|---|---|---|
| `planning_minutes` | Nếu timer có chạy (`elapsed_seconds > 0`): chuyển sang `float(elapsed_seconds / 60.0)` — bắt buộc là `float` hữu hạn `> 0.0`, không phải `bool`. Nếu timer chưa từng chạy (`IDLE` hoặc vừa `RESET` chưa chạy lại): truyền `None` (hoặc nhắc bác sĩ xác nhận ghi `None`). | Không bao giờ truyền `0.0`, số âm, `NaN`, `Inf`, hay `bool` (`store.py:126-128`, `I014R_DONE.md:6`). |
| `baseline_minutes` | Ô nhập tùy chọn *"Thời gian ước tính theo cách thông thường (phút)"*. Nếu để trống → `None`. Nếu có nhập → ép `float`, bắt buộc hữu hạn `> 0.0` (không phải `bool`). | Nếu người dùng nhập `<= 0` hoặc chữ không hợp lệ → tô đỏ ô nhập và khóa nút duyệt tới khi sửa hoặc xóa trống về `None`. |

---

## 7. Tương thích Đa nền tảng (Slicer ≥ 5.8) & Xử lý Lỗi Fail-Closed

### 7.1. Ràng buộc Môi trường Slicer ≥ 5.8 / Python 3.9+ / Qt 5.15 / Windows + macOS

1. **Tương thích Python 3.9 (`ENVIRONMENT.md:19`, `CURRENT_STATE.md:3`, `DECISIONS.md:34`):**
   - Bắt buộc `from __future__ import annotations` ở đầu file.
   - **Cấm** dùng cú pháp Python ≥ 3.10 ở runtime: không `match/case`, không `zip(..., strict=True)`, không `dataclass(slots=True)` / `kw_only=True`, không viết `isinstance(x, int | float)` (dùng `(int, float)`), không dùng `datetime.UTC` hay `Self` (dùng `datetime.timezone.utc`).
   - Không dùng API chỉ có ở `numpy >= 2.0`; thực tế `decision_panel.py` không cần tính toán mảng numpy trực tiếp.
2. **Tương thích Qt 5.15 / PythonQt trong Slicer 5.8 & 5.10 (`I009_slicer_api_notes.md:144`):**
   - **Không dùng `qt.Signal`** trong class PythonQt (nguy cơ crash trong Slicer); dùng cơ chế danh sách callback Python thuần (`list[Callable]`).
   - Không mở `QMessageBox` chặn luồng trong `DecisionPanelPresenter` (lỗi trả về state/banner hoặc callback UI để test ngoài Slicer không bị treo modal).
3. **Đường dẫn, UTF-8 & Font tiếng Việt (`ENVIRONMENT.md:15-16`, `WP03_slicer_shell_SPEC.md:297-302`):**
   - Mọi đường dẫn (`config/reviewers.json`, `ekb.jsonl`) dùng `pathlib.Path`; cấm hardcode `/Users/...`, `C:\...` hay ghép chuỗi `/` / `\`.
   - Mở mọi file bằng `encoding="utf-8"`; mọi JSON preview dùng `json.dumps(..., ensure_ascii=False, allow_nan=False)`.
   - Font bảng/nhãn Qt: danh sách fallback đa nền tảng (`Segoe UI`, `Arial`, `DejaVu Sans` trên Windows; `.AppleSystemUIFont`, `Helvetica Neue`, `DejaVu Sans` trên macOS). Không render chữ tiếng Việt qua `vtkTextActor` mặc định.

### 7.2. Bảng Trạng thái Lỗi Fail-Closed (`UI Status = BLOCKED`)

| Mã | Tình huống lỗi | Nguồn / Điều kiện phát hiện | Hành vi Fail-Closed bắt buộc của Panel |
|---|---|---|---|
| **E1** | `result.no_feasible == True` (`fronts == []`) | `decision_result_dict["fronts"] == []` (`engine.py:34-35`) | Khu vực A hiện banner đỏ: *"Không có phương án khả thi nào đạt tất cả ràng buộc cứng"*. Giữ nguyên Khu vực C (`rejected`) để xem lý do; **tuyệt đối không tự nới ngưỡng**. Chỉ cho phép: (a) Override một phương án ở Khu vực C kèm `_override`, (b) bấm `"Bác bỏ tất cả"` kèm `_overall`, hoặc (c) quay lại Bước 7. |
| **E2** | Thiếu/hỏng `config/reviewers.json` hoặc `clinician_id` là AI/không có trong allowlist | `FileNotFoundError`, `JSONDecodeError`, danh sách rỗng, `_is_ai(clinician_id)` hoặc không khớp `reviewers.json` | Khóa cứng nút `"Duyệt (Approve)"` và `"Bác bỏ tất cả (Reject All)"`, hiện banner cảnh báo đỏ: *"Chưa xác thực được bác sĩ duyệt từ `config/reviewers.json` — AI/agent và tài khoản ngoài danh sách bị chặn phê duyệt"*. |
| **E3** | Hỏng chuỗi hash EKB hoặc lỗi ghi `KnowledgeBase` | `KnowledgeError` từ `verify()`, `records()`, hoặc `record_review(...)` (`store.py:74-190`) | **Hủy ghi ngay lập tức**, **KHÔNG** gọi `on_review_committed`, **KHÔNG** chuyển `ReviewGraph` sang `approved`, giữ Bước 9 khóa (`BLOCKED`). Hiện thông báo lỗi đã lọc sạch (không lộ giá trị PII). |
| **E4** | Bước trước chưa duyệt / `superseded` hoặc lệch `DecisionResult` ↔ `candidates` / `DecisionConfig` | `upstream_approved=False`, lệch `config_version`, lệch `objectives`, thiếu ID trong `candidates`, hoặc thiếu `proposal_record_id` | Chuyển toàn bộ panel sang `BLOCKED`, vô hiệu hóa chọn/sửa/duyệt, yêu cầu quay lại Bước 7 tính và duyệt lại `implant_candidates` / `augmentation_plan`. |
| **E5** | `PlanTolerance` hoặc `DecisionConfig` không hợp lệ | `DecisionError` (`approved_by` là AI hoặc ngưỡng âm / `NaN` / `Inf`) | Vào trạng thái `BLOCKED`, báo lỗi cấu hình ngưỡng thiếu người duyệt hợp lệ. |
| **E6** | Thiếu lý do thay đổi / thiếu `_override` / pose 3D suy biến | `changed_fields` còn khóa thiếu `code` hoặc `text.strip() == ""` (hoặc `text is None`), hoặc `FrameError`/`DecisionError` từ pose | Giữ nút `"Duyệt"` ở trạng thái disabled, tô viền đỏ từng hàng thiếu lý do. Nếu pose 3D suy biến/lỗi rigid → từ chối cập nhật, giữ `edited_plan` hợp lệ gần nhất và hiện cảnh báo. |
| **E7** | Bảng giá hết hạn / thiếu hạng mục | `CostError` (`ivn/cost.py:48-187`) | Hiển thị `"không tính được"` cho chi phí và banner *"Bảng giá hết hạn/không hợp lệ — ẩn ước tính chi phí"*; **không hiển thị `0 VND`**. |
| **E8** | Proposal đã có `review` trước đó (mở lại Bước 8) | `rec["review"] is not None` (`store.py:90-91`) | Mở panel ở **Chế độ Chỉ đọc (Reviewed)** hiển thị verdict, lý do, deltas, thời gian đã ghi. Cung cấp nút *"Tạo phiên bản đề xuất mới"* (qua Bước 7 / `ReviewGraph.new_version`) thay vì gọi đè `record_review`. |

---

## 8. Checklist Kiểm thử Bằng tay cho Bác sĩ trên Máy trạm Windows (≤ 15 mục)

> Thực hiện trên **máy trạm Windows x64 phòng khám** với **3D Slicer ≥ 5.8** sau khi triển khai `A9-04` + `decision_panel.py`. Chạy qua **phantom synthetic trước**, sau đó mới kiểm trên **ca R46 (ống thần kinh)** và **ca R16 (xoang hàm)** đã ẩn danh.

- [ ] **C1 — Không có nhãn "Tốt nhất" & Disclaimer `ordering_rule`:** Mở Bước 8, xác nhận banner `"Thứ tự trình bày tạm thời không dùng trọng số; không có phương án tốt nhất tuyệt đối"` luôn hiển thị; tuyệt đối không có nhãn "Best / Tốt nhất", điểm số tổng hợp hay thứ hạng cứng.
- [ ] **C2 — Cột động & Đơn vị chuẩn:** Kiểm tra các cột mục tiêu khớp đúng `DecisionConfig.objectives` kèm các cột hình học (`diameter_mm`, `length_mm`, `graft_type`, `graft_volume_mm3`, `catalog_ref`) và đơn vị (`mm`, `deg`, `mm³`, `VND`).
- [ ] **C3 — Hiển thị `None` fail-closed:** Trên ca thiếu một chỉ số (vd `residual_bone_height_mm` ở R46 hoặc `graft_volume_mm3` khi không ghép), xác nhận ô hiển thị đúng **`"không tính được"`**, không bao giờ hiện `0` hoặc ô trống.
- [ ] **C4 — Khu vực B (Bị trội) thu gọn & "Bị trội bởi":** Xác nhận Khu vực B mặc định đóng; khi mở rộng, mỗi dòng đều hiện rõ `"Bị trội bởi: <ID>"` khớp phương án ở Front trên.
- [ ] **C5 — Khu vực C (Bị loại) & Gate `_override`:** Xác nhận Khu vực C tách riêng kèm mã ràng buộc và lý do loại; chọn thử `"Chọn vượt rào (Override)"` → nút `"Duyệt"` phải bị khóa cho tới khi nhập đủ mã và giải thích `_override`.
- [ ] **C6 — Chọn phương án, Kéo 3D & Đổi thông số:** Chọn một phương án ở Front 1, kéo platform/trục trên khung 3D/MPR và đổi đường kính/chiều dài/mã catalog/kiểu ghép trong inspector → hình trụ 3D và 3 mặt cắt trực giao cập nhật theo, dải nhắc số đo gốc lỗi thời bật lên.
- [ ] **C7 — Live Delta (`plan_deltas`) gồm `catalog_ref` & `graft_volume_mm3` (`None ↔ số`):** Kiểm tra bảng delta nhảy số thực ngay khi kéo 3D (`platform_shift_mm`, `apex_shift_mm`, `axis_angle_deg`) và khi đổi `catalog_ref` hoặc chuyển `graft_type` từ `"none"` (`None`) sang `"gbr"` (số thực) và ngược lại.
- [ ] **C8 — Ép nhập Lý do có Cấu trúc & Nút Reset:** Thử bỏ trống ô giải thích hoặc chỉ gõ dấu cách (hoặc chưa chọn `REASON_CODES`) → nút `"Duyệt"` phải bị vô hiệu hóa; điền đủ mọi mục thay đổi → nút `"Duyệt"` mở; bấm `"Khôi phục phương án gốc"` → delta về 0 và có thể duyệt `verdict="accepted"`.
- [ ] **C9 — Cổng Danh tính Người duyệt (`config/reviewers.json`):** Thử đăng nhập ID ngoài `config/reviewers.json` hoặc tên `"ai"` / `"agent-test"` → nút `"Duyệt"` và `"Bác bỏ tất cả"` bị khóa. Đổi sang ID bác sĩ có trong `config/reviewers.json` → nút mở bình thường.
- [ ] **C10 — Đánh dấu Vi phạm (`flagged_violation_ids`):** Tích cờ vi phạm ở 1–2 phương án thuộc Khu vực A/B (xác nhận Khu vực C không tích được), hoàn tất duyệt và kiểm tra trong `ekb.jsonl` danh sách `flagged_violation_ids` không chứa ID trùng lặp.
- [ ] **C11 — Luồng "Bác bỏ tất cả (`Reject All`)" + Lý do tổng:** Bấm `"Bác bỏ tất cả"`, xác nhận bắt buộc có lý do `"_overall"`, ghi thành công `verdict="rejected_all"` vào `ekb.jsonl`, và Bước 9 vẫn bị khóa nếu không có phương án được duyệt.
- [ ] **C12 — Đồng hồ Lập kế hoạch (`PlanningTimer`) & Tiếng Việt UTF-8:** Thử `Bắt đầu → Tạm dừng → Tiếp tục → Đặt lại → Bắt đầu` và nhập `baseline_minutes` → hoàn tất duyệt và kiểm tra `ekb.jsonl` lưu đúng `planning_minutes > 0`, `baseline_minutes`, không lỗi dấu tiếng Việt trên Windows.
- [ ] **C13 — Fail-Closed `no_feasible` & Chống sửa tay `ekb.jsonl`:** Thử bộ cấu hình không có phương án đạt ràng buộc → Khu vực A báo lỗi rõ, không tự nới ngưỡng. Thử sửa 1 ký tự trong `ekb.jsonl` rồi mở lại Bước 8 → panel khóa `BLOCKED` do `KnowledgeError` và không cho xuất báo cáo Bước 9.
- [ ] **C14 — Nối Bước 9 & `Chế độ Tư vấn Bệnh nhân` + Log sạch:** Sau khi bấm `"Duyệt"`, xác nhận Bước 9 mở khóa, chuyển sang `Chế độ Tư vấn Bệnh nhân` chỉ thấy phương án đã duyệt (ẩn bảng bị loại/override), và chạy `scripts/collect_logs.py` kiểm tra log không chứa PHI hay file DICOM/mesh.
