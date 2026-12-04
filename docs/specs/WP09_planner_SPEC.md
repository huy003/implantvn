# WP-09 / A5-01 — Đặc tả kỹ thuật Implant Planner (`ivn.planner` & `ivn.decision.adapter`)

> **Trạng thái:** SPEC (A5-01 / I005) — chờ Technical Lead duyệt trước khi mở `I019` (`ivn/decision/adapter.py` + `tests/contracts/test_de03_adapter.py`) và `A5-04` (`ivn/planner.py`).
> **Phạm vi lâm sàng V1:** Implant một răng đơn lẻ theo phục hình (prosthetically driven), hỗ trợ hai đường giải phẫu đại diện **R46** (hàm dưới — ống thần kinh) và **R16** (hàm trên — xoang hàm) (`PROJECT_CONTEXT.md:15-16`, `docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:91-116`).
> **Hệ tọa độ duy nhất:** `CBCT_LPS` (mm). Đổi LPS↔RAS chỉ qua `ivn.frames` (`AGENTS.md:20`, `ivn/frames.py:1-5`).
> **Ngôn ngữ/Runtime:** Python 3.10+, pure CPU (`numpy` / `scipy`), tương thích Windows x64 và macOS (`ENVIRONMENT.md:14-22`).

---

## Mục lục

1. [Phạm vi & ranh giới kiến trúc](#1-phạm-vi--ranh-giới-kiến-trúc)
2. [Mô hình dữ liệu vào / ra (Python 3.10+ Dataclasses)](#2-mô-hình-dữ-liệu-vào--ra-python-310-dataclasses)
3. [Chiến lược sinh lưới ứng viên tất định](#3-chiến-lược-sinh-lưới-ứng-viên-tất-định)
4. [Ánh xạ sang `ivn.decision.Candidate` & Bảng chuẩn hóa Metric](#4-ánh-xạ-sang-ivndecisioncandidate--bảng-chuẩn-hóa-metric)
5. [Phép đo & ràng buộc hình học (kèm trích dẫn nguồn)](#5-phép-đo--ràng-buộc-hình-học-kèm-trích-dẫn-nguồn)
6. [Nguyên tắc không ngưỡng lâm sàng mặc định (`THAM_SO_MO`)](#6-nguyên-tắc-không-ngưỡng-lâm-sàng-mặc-định-tham_so_mo)
7. [Quy tắc Fail-Closed (Raise vs `None`)](#7-quy-tắc-fail-closed-raise-vs-none)
8. [Cross-platform & Ngân sách hiệu năng / bộ nhớ](#8-cross-platform--ngân-sách-hiệu-năng--bộ-nhớ)
9. [Ma trận Test Case cho `I019` (Adapter) và `A5-04` (Planner)](#9-ma-trận-test-case-cho-i019-adapter-và-a5-04-planner)

---

## 1. Phạm vi & ranh giới kiến trúc

### 1.1. Vai trò trong luồng quyết định V1

Theo `docs/ARCHITECTURE.md:19-33,56-61` và `docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:244-269`:

```text
ivn.catalog (A5-02) ──────┐
ivn.crown / axis (A5-03) ─┼─► ivn.planner (A5-04): sinh lưới pose × catalog × kịch bản ghép
ivn.geom / ivn.sinus ─────┤         │
ivn.cost (A9-00) ─────────┘         ▼
                          ivn.decision.adapter (I019 / A7-03): đo chỉ số + đóng gói Candidate
                                    │  list[ivn.decision.Candidate] (KHÔNG xếp hạng, KHÔNG lọc)
                                    ▼
                          ivn.decision.decide(candidates, DecisionConfig) (A7-00/01)
                             1. Loại theo ràng buộc cứng (thiếu số / None / NaN → loại fail-closed)
                             2. Tập Pareto không trọng số (non_dominated_sort)
                                    │
                                    ▼
                          ivn.options (A7-04) + Slicer UI (A9) → Bác sĩ chọn/hiệu chỉnh → ivn.knowledge
```

### 1.2. Bất biến kiến trúc bắt buộc (Zero-Ranking & Non-Clinical-Judgment)

1. **Planner KHÔNG xếp hạng và KHÔNG chọn phương án tối ưu:** `ivn.planner` không được sắp xếp kết quả theo điểm, không gộp tiêu chí bằng trọng số, và không gán nhãn "tốt nhất" (`docs/ARCHITECTURE.md:25,31,57`, `ivn/decision/engine.py:3-5`).
2. **Planner KHÔNG lọc bỏ ứng viên theo ngưỡng lâm sàng:** Ngay cả ứng viên chạm ống thần kinh, thủng xoang, hay thiếu bản xương vẫn phải được giữ lại trong đầu ra `list[Candidate]` với đầy đủ số đo (hoặc `None` nếu không đo được), để `ivn.decision.decide(...)` thực hiện loại có lý do giải trình (`rejected[id]`, `ivn/decision/constraints.py:37-46`) và lưu vết vào `ivn.knowledge.KnowledgeBase` (`ivn/knowledge/store.py:61-72`).
3. **Lập kế hoạch theo phục hình (Prosthetic-driven):** Điểm xuất phát của lưới tìm kiếm là **vị trí platform và trục phục hình lý tưởng** từ mão ảo đã được bác sĩ/quy trình F08 xác nhận, không đặt trụ chỉ theo vùng xương rộng nhất (`docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:246,260`).
4. **Chỉ dùng catalog thật / được duyệt:** Mọi ứng viên đều phải xuất phát từ `CatalogItem` hợp lệ có `catalog_ref` khác rỗng (`ivn/geom/geometry.py:28`, `ivn/decision/model.py:39`, `docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:259`).
5. **Không tự chỉ định ghép xương / nâng xoang:** Planner không tự suy đoán chỉ định lâm sàng hay tiên lượng sinh học (`ivn/geom/geometry.py:163,237-238`, `docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:268,272,289,293`). Mặc định planner chỉ sinh ứng viên `graft_type="none"`. Các kịch bản `"gbr"`, `"sinus_lift_crestal"`, `"sinus_lift_lateral"` chỉ được sinh khi bác sĩ cung cấp `GraftScenario` tường minh (có `indicated_by` là người dùng chuyên môn và `target_bone` hợp lệ).
6. **Không suy diễn mật độ / độ ổn định xương:** Planner không chuyển gray value CBCT thành HU hay D1–D4 và không tính primary stability (`docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:54-55,225-228`).
7. **Tách lớp logic đo (`adapter.py`) và lớp sinh ứng viên (`planner.py`):**
   - `ivn.decision.adapter` (`I019`, `outputs/agent_mailbox/to_carbon/I019.md:9`) chịu trách nhiệm đo toàn bộ chỉ số cho một `ImplantPlan` thành `ivn.decision.Candidate` (dùng chung logic với batch planner để không trùng lặp code).
   - `ivn.planner` (`A5-04`) sinh tập `ImplantPlan` có giới hạn tổ hợp và tái sử dụng ROI/EDT cache cho `adapter`.
8. **Ràng buộc trạng thái duyệt (`ivn.review`):** Nếu bất kỳ artifact đầu vào nào (segmentation mask, registration transform, virtual crown) đổi version trong `ReviewGraph`, kết quả planner cũ trở thành `superseded` (`ivn/review.py:62-75`); báo cáo lâm sàng chỉ dùng khi toàn bộ chuỗi upstream đạt `approved` (`ivn/review.py:53-56,95-96`).

---

## 2. Mô hình dữ liệu vào / ra (Python 3.10+ Dataclasses)

Mọi tọa độ không gian đều nằm trong hệ `CBCT_LPS` (mm). Mọi vector trục có chiều **từ tâm platform về tâm apex** (`platform -> apex`), khớp với `ImplantPlan.axis_lps` (`ivn/decision/model.py:31,36`) và `Implant.axis` (`ivn/geom/geometry.py:25-26,35-37`).

### 2.1. Khế ước kiểu dữ liệu liên WP (External Contracts)

Planner phụ thuộc các kiểu dữ liệu sau từ các WP song song:

| Kiểu | Module nguồn | WP | Trường bắt buộc planner đọc |
|---|---|---|---|
| `Volume` | `ivn.geom.dicom_io` | A1-00 (đã có) | `data` `[k,j,i]`, `affine` `4x4`, `spacing` `(sx,sy,sz)`, `series_uid`, `provenance` (`ivn/geom/dicom_io.py:22-27`) |
| `LabelMap` | `ivn.geom.grid` | A4-01 (`TASK_BOARD.md:34`) | `data: np.ndarray` (`bool`, shape `[k,j,i]`), `affine: np.ndarray` (`4x4` LPS mm); `docs/ARCHITECTURE.md:53` |
| `CatalogItem` | `ivn.catalog` | A5-02 (`TASK_BOARD.md:36`) | `catalog_ref: str`, `brand: str`, `model: str`, `implant_kind: str`, `diameter_mm: float`, `length_mm: float`, `platform_diameter_mm: float \| None`, `price_item_key: str \| None` (`docs/ARCHITECTURE.md:56`) |
| `ImplantPlan`, `Candidate` | `ivn.decision.model` | A7-00 (đã có) | `ImplantPlan` (`ivn/decision/model.py:29-70`), `Candidate` (`ivn/decision/model.py:73-90`) |

> **Lưu ý về `Catalog` approval:** Vì `A5-02` đang phát triển song song, `PlannerInput` nhận `catalog: Sequence[CatalogItem]` kèm `CatalogApproval` (hoặc metadata `catalog_version`, `approved_by`) để kiểm tra fail-closed rằng catalog có nguồn gốc rõ ràng và không trống. Bất kỳ `CatalogItem` nào có `catalog_ref is None` hoặc rỗng đều bị từ chối (`ivn/geom/geometry.py:28`).

### 2.2. Định nghĩa Dataclasses đầu vào & cấu hình

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, Sequence

import numpy as np

from ivn.decision.model import Candidate, ImplantPlan
from ivn.geom.dicom_io import Volume


class PlannerError(Exception):
    """Lỗi fail-closed ở đầu vào, cấu hình, hệ tọa độ, hoặc quá tải lưới tìm kiếm."""


class LabelMapLike(Protocol):
    """Hợp đồng tối thiểu của LabelMap từ ivn.geom.grid (A4-01)."""
    data: np.ndarray      # bool, shape == volume.data.shape
    affine: np.ndarray    # float64 (4, 4) voxel -> CBCT_LPS mm


class CatalogItemLike(Protocol):
    """Hợp đồng tối thiểu của CatalogItem từ ivn.catalog (A5-02)."""
    catalog_ref: str | None
    brand: str
    model: str
    implant_kind: str              # vd: "standard", "short", "narrow"
    diameter_mm: float
    length_mm: float
    platform_diameter_mm: float | None
    price_item_key: str | None     # ánh xạ sang key trong ivn.cost price_catalog["items"]


@dataclass(frozen=True)
class CatalogMetadata:
    """Thông tin phê duyệt catalog trụ implant của phòng khám."""
    catalog_id: str
    version: str
    approved_by: str               # BẮT BUỘC là người duyệt; AI/rỗng -> PlannerError
    source: str                    # tên/phiên bản bảng catalog phòng khám


@dataclass(frozen=True)
class ProstheticTarget:
    """Mục tiêu phục hình (đầu ra của F08 / A5-03) trong CBCT_LPS mm."""
    site_fdi: int                                       # FDI 11..18, 21..28, 31..38, 41..48
    ideal_platform_lps: tuple[float, float, float]      # tâm platform lý tưởng theo mão (LPS mm)
    ideal_axis_lps: tuple[float, float, float]          # vector đơn vị platform -> apex (LPS)
    buccolingual_dir_lps: tuple[float, float, float]    # vector hướng ngoài (buccal = +dir, lingual/palatal = -dir)
    crown_id: str | None = None                         # ID revision của mão ảo (F08)
    registration_transform_id: str | None = None        # ID transform IOS->CBCT đã assert_rigid (F07)
    crown_vertices_lps: np.ndarray | None = None        # (N, 3) float64 mm (tùy chọn, đã qua mesh_qc + assert_rigid)
    crown_faces: np.ndarray | None = None               # (M, 3) int64 (tùy chọn)
    prosthetic_space_mm: float | None = None            # khoảng hở phục hình tĩnh tới đối kháng (nếu F08 cung cấp)


@dataclass(frozen=True)
class AnatomyMasks:
    """Tập mask giải phẫu đã kiểm định lưới trên CÙNG Volume.affine (LPS mm)."""
    bone: LabelMapLike                                  # BẮT BUỘC, không được rỗng
    mandibular_canal: LabelMapLike | None = None        # Kỳ vọng cho hàm dưới (R46); None/rỗng -> metric None
    maxillary_sinus: LabelMapLike | None = None         # Kỳ vọng cho hàm trên (R16); tách biệt khỏi bone
    sinus_mucosa: LabelMapLike | None = None            # Lớp niêm mạc xoang dày tùy chọn (A2-03/04, I006)
    adjacent_roots: LabelMapLike | None = None          # Chân răng kế cận (vd R45/R47 hoặc R15/R17)


@dataclass(frozen=True)
class GraftScenario:
    """Kịch bản ghép xương / nâng xoang DO BÁC SĨ CHỈ ĐỊNH (không tự suy diễn)."""
    graft_type: Literal["gbr", "sinus_lift_crestal", "sinus_lift_lateral"]
    indicated_by: str                                   # BẮT BUỘC là bác sĩ; AI/rỗng -> PlannerError
    target_bone: LabelMapLike | np.ndarray | None       # Mask bool hoặc occupancy float32 [0,1] trên lưới Volume
    roi: LabelMapLike | None = None                     # ROI giới hạn vùng ghép (khuyến nghị, A4-02/A6)
    planned_sinus_elevation_mm: float | None = None     # Độ nâng sàn xoang dự kiến nếu bác sĩ chỉ định (mm)
    scenario_note: str = ""


@dataclass(frozen=True)
class SearchGridConfig:
    """Lưới tìm kiếm rời rạc quanh vị trí/trục phục hình lý tưởng.

    Mọi khoảng dịch và góc nghiêng đều là tham số truyền vào — KHÔNG tự gắn ngưỡng lâm sàng.
    Thứ tự các tuple quyết định thứ tự sinh ứng viên tất định (không dùng random/seed).
    """
    apical_offsets_mm: tuple[float, ...]                # dịch dọc theo ideal_axis_lps (+ = sâu về phía chóp)
    buccolingual_offsets_mm: tuple[float, ...]          # dịch theo hướng ngoài-trong (+ = phía ngoài/buccal)
    mesiodistal_offsets_mm: tuple[float, ...]           # dịch theo hướng gần-xa vuông góc trục & BL
    tilt_angles_deg: tuple[float, ...]                  # góc nghiêng so với ideal_axis_lps (>= 0)
    tilt_azimuths_deg: tuple[float, ...]                # góc phương vị trong mặt phẳng (BL, MD); góc 0 chỉ sinh 1 lần
    max_candidates: int                                 # trần tổ hợp bắt buộc > 0 (chặn nổ bộ nhớ/CPU)
    allowed_implant_kinds: tuple[str, ...] | None = None
    catalog_subset_refs: tuple[str, ...] | None = None


@dataclass(frozen=True)
class MeasurementConfig:
    """Tham số đo hình học — BẮT BUỘC có người duyệt, KHÔNG có hằng số lâm sàng mặc định."""
    config_version: str
    approved_by: str                                    # bác sĩ duyệt cấu hình đo; AI/rỗng -> PlannerError
    min_wall_mm: float                                  # THAM_SO_MO — bắt buộc > 0 (ivn/geom/geometry.py:162)
    error_budget_mm: float                              # THAM_SO_MO — bắt buộc >= 0 (ivn/geom/geometry.py:74)
    depth_sample_step_mm: float = 1.0                   # bước lấy mẫu số học dọc [0, length_mm] (không phải ngưỡng lâm sàng)
    surface_step_mm: float = 0.1                        # bước lấy mẫu bề mặt trụ (ivn/geom/geometry.py:54)
    width_step_mm: float = 0.05                         # bước ray đo bề rộng (ivn/geom/geometry.py:130)
    width_max_half_mm: float = 15.0                     # nửa chiều dài ray đo bề rộng (ivn/geom/geometry.py:130)
    roi_padding_mm: float = 15.0                        # lề ROI số học cho EDT/crop (>= width_max_half_mm)
    affine_tol: float = 1e-4                            # sai số số học so khớp ma trận affine 4x4


@dataclass(frozen=True)
class CostInputs:
    """Đầu vào chi phí tất định (nối ivn.cost). Tùy chọn; nếu thiếu -> estimated_cost_vnd = None."""
    price_catalog: dict                                 # đã hoặc sẽ kiểm qua ivn.cost.load_price_catalog
    today_iso: str | None = None                        # bắt buộc nếu price_catalog chưa có 'checked_on'
    base_items: tuple[str, ...] = ()                    # hạng mục chung ngoài trụ (vd abutment, crown)
    graft_items_by_type: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class PlannerConfig:
    """Cấu hình gộp cho một lần chạy planner (không chứa ngưỡng lâm sàng mặc định)."""
    search_grid: SearchGridConfig
    measurement: MeasurementConfig
    cost_inputs: CostInputs | None = None
    include_non_graft_baseline: bool = True             # luôn cho phép thử phương án graft_type="none" nếu True


@dataclass(frozen=True)
class PlannerInput:
    """Đầu vào toàn phần của ivn.planner.plan_candidates / plan_with_diagnostics."""
    case_ref: str                                       # mã giả danh [A-Za-z0-9_-]{1,64}, không PII
    volume: Volume
    masks: AnatomyMasks
    prosthetic: ProstheticTarget
    catalog: Sequence[CatalogItemLike]
    catalog_meta: CatalogMetadata
    config: PlannerConfig
    graft_scenarios: tuple[GraftScenario, ...] = ()


@dataclass(frozen=True)
class PlannerOutput:
    """Đầu ra có chẩn đoán kèm danh sách Candidate chuẩn cho ivn.decision.decide."""
    candidates: list[Candidate]
    roi_bbox_ijk: tuple[tuple[int, int, int], tuple[int, int, int]]
    pose_count: int
    catalog_count: int
    scenario_count: int
    provenance: dict
```

### 2.3. Hai hàm public chính

1. `ivn.decision.adapter.build_candidate(plan: ImplantPlan, volume: Volume, masks: AnatomyMasks, measurement: MeasurementConfig, *, candidate_id: str, prosthetic: ProstheticTarget | None = None, cost_inputs: CostInputs | None = None, price_item_key: str | None = None, target_bone: LabelMapLike | np.ndarray | None = None, augmentation_roi: LabelMapLike | None = None, metric_names: Sequence[str] | None = None, _context: MeasurementContext | None = None) -> Candidate`
   - Đo toàn bộ hoặc tập con `metric_names` cho **một** `ImplantPlan` và trả về `ivn.decision.Candidate`.
   - Khớp hợp đồng stub được yêu cầu ở `outputs/agent_mailbox/to_carbon/I019.md:9`.
2. `ivn.planner.plan_candidates(planner_input: PlannerInput) -> list[Candidate]`
   - Hợp đồng chính theo `docs/ARCHITECTURE.md:57`: trả trực tiếp `list[ivn.decision.Candidate]`, giữ đúng thứ tự tất định.
   - `ivn.planner.plan_with_diagnostics(planner_input: PlannerInput) -> PlannerOutput`: trả kèm metadata ROI & provenance phục vụ audit/Slicer/KnowledgeBase.

---

## 3. Chiến lược sinh lưới ứng viên tất định

### 3.1. Hệ tọa độ cục bộ tại vị trí phục hình (`CBCT_LPS`)

Từ `ProstheticTarget`, planner dựng một cơ sở trực chuẩn thuận tay phải $(\hat{b}, \hat{m}, \hat{a})$ trong `CBCT_LPS`:

1. $\hat{a} = \dfrac{\text{ideal\_axis\_lps}}{\|\text{ideal\_axis\_lps}\|_2}$ (hướng từ platform về apex). Nếu $\|\text{ideal\_axis\_lps}\|_2 < 10^{-9}$ → raise `PlannerError`.
2. $\mathbf{b}_{\perp} = \text{buccolingual\_dir\_lps} - (\text{buccolingual\_dir\_lps} \cdot \hat{a})\,\hat{a}$ (chiếu trực giao trục theo đúng quy ước `ivn/geom/geometry.py:134-135`). Nếu $\|\mathbf{b}_{\perp}\|_2 < 10^{-9}$ → raise `PlannerError`. Đặt $\hat{b} = \mathbf{b}_{\perp} / \|\mathbf{b}_{\perp}\|_2$ (`+` = ngoài/buccal, `-` = trong/lingual–palatal).
3. $\hat{m} = \hat{a} \times \hat{b}$ (vuông góc mặt phẳng $(\hat{a}, \hat{b})$, định hướng gần–xa cục bộ). Kiểm tra $\det([\hat{b}, \hat{m}, \hat{a}]) > 0.999$.

### 3.2. Sinh lưới tịnh tiến & góc nghiêng (không dùng ngẫu nhiên)

Với mỗi bộ tham số trong `SearchGridConfig`:

1. **Khử trùng ở góc nghiêng $0^\circ$:**
   - Tạo danh sách cặp góc nghiêng $(\theta, \phi)$ theo thứ tự:
     - Với mỗi $\theta \in \text{tilt\_angles\_deg}$ (yêu cầu $\theta \ge 0$ và hữu hạn):
       - Nếu $\theta == 0.0$: chỉ sinh **một** cặp $(0.0, 0.0)$ (không lặp lại theo `tilt_azimuths_deg`).
       - Nếu $\theta > 0.0$: sinh $(\theta, \phi)$ với mọi $\phi \in \text{tilt\_azimuths\_deg}$.
   - Trục trụ tương ứng:
     $$\hat{u}_{\perp}(\phi) = \cos\phi\,\hat{b} + \sin\phi\,\hat{m}, \qquad \hat{a}(\theta, \phi) = \cos\theta\,\hat{a} + \sin\theta\,\hat{u}_{\perp}(\phi)$$
   - Dễ kiểm chứng giải tích: $\|\hat{a}(\theta, \phi)\|_2 = 1$ và $\arccos(\hat{a}(\theta, \phi) \cdot \hat{a}) = \theta$ (nếu $0 \le \theta \le 180^\circ$).
2. **Tịnh tiến điểm platform:**
   $$\mathbf{p}(d_a, d_b, d_m) = \text{ideal\_platform\_lps} + d_a\,\hat{a} + d_b\,\hat{b} + d_m\,\hat{m}$$
   với $d_a \in \text{apical\_offsets\_mm}$, $d_b \in \text{buccolingual\_offsets\_mm}$, $d_m \in \text{mesiodistal\_offsets\_mm}$.
3. **Danh sách kịch bản ghép:**
   - Nếu `config.include_non_graft_baseline=True`: đưa `("none", None)` vào đầu danh sách kịch bản.
   - Nối tiếp từng `GraftScenario` trong `graft_scenarios`. (Nếu cả `config.include_non_graft_baseline=False` và `graft_scenarios` rỗng → raise `PlannerError`).
4. **Lọc catalog đầu vào (chỉ lọc theo danh mục người dùng chọn, KHÔNG lọc theo ngưỡng lâm sàng):**
   - Kiểm tra từng `CatalogItem`: `catalog_ref` khác rỗng/khác `None`, không trùng `catalog_ref`, `diameter_mm > 0`, `length_mm > 0`.
   - Áp dụng bộ lọc rõ ràng `config.search_grid.allowed_implant_kinds` và `config.search_grid.catalog_subset_refs` nếu caller truyền vào; nếu tập catalog sau lọc rỗng → raise `PlannerError`.
5. **Chặn bùng nổ tổ hợp trước khi cấp phát (Bounded Combinatorial Guard):**
   $$N_{\text{total}} = N_{\text{apical}} \times N_{\text{BL}} \times N_{\text{MD}} \times N_{\text{tilt\_pairs}} \times N_{\text{catalog}} \times N_{\text{scenarios}}$$
   Nếu $N_{\text{total}} == 0$ hoặc $N_{\text{total}} > \text{config.search\_grid.max\_candidates}$ → **raise `PlannerError` ngay lập tức**, trước khi tạo đối tượng hay chạy hình học.
6. **Thứ tự duyệt tất định (Seed-free determinism):**
   - Vòng ngoài đến vòng trong cố định:
     `for scenario in scenarios:`
     `  for item in filtered_catalog:`
     `    for da in apical_offsets_mm:`
     `      for db in buccolingual_offsets_mm:`
     `        for dm in mesiodistal_offsets_mm:`
     `          for (theta, phi) in unique_tilt_pairs:`
   - Không phụ thuộc `set` iteration order, `random`, timestamp hay thread scheduling. Cùng đầu vào cho ra cùng danh sách `Candidate` từng bit.

---

## 4. Ánh xạ sang `ivn.decision.Candidate` & Bảng chuẩn hóa Metric

### 4.1. Cấu trúc `Candidate` (khớp `ivn/decision/model.py:29-90`)

> **Lưu ý quan trọng về tên thuộc tính:** Trong `ivn/decision/model.py:79-81`, dataclass `Candidate` có trường **`id: str`** (khi gọi `.to_dict()` trả về `{"id": ..., "plan": ..., "metrics": ...}` tại `ivn/decision/model.py:86`), và trường `plan` là instance **`ImplantPlan`** (`ivn/decision/model.py:30-70`), chuyển sang `dict` qua `plan.to_dict()`.

Mỗi cặp `(CatalogItem, pose_idx, scenario)` ánh xạ sang:

- **`Candidate.id: str`**:
  - Quy tắc đặt ID tất định, duy nhất, hợp lệ với JSON & KnowledgeBase:
    `f"{safe_ref}__p{pose_idx:04d}__{scenario_key}"`
    trong đó `safe_ref` là `catalog_ref` chuẩn hóa ký tự `[A-Za-z0-9_.-]`, `pose_idx` là chỉ số thứ tự pose `0 .. N_poses-1`, và `scenario_key` là `"none"` hoặc `f"{graft_type}_{scenario_idx}"`.
  - Trước khi trả danh sách, kiểm tra `len(set(c.id for c in candidates)) == len(candidates)` (khớp check ở `ivn/decision/engine.py:45-47`).
- **`Candidate.plan: ImplantPlan`**:
  - `implant_kind = item.implant_kind`
  - `diameter_mm = float(item.diameter_mm)`
  - `length_mm = float(item.length_mm)`
  - `platform_lps = tuple(float(x) for x in p)`
  - `axis_lps = tuple(float(x) for x in a_tilted)` (`ImplantPlan.__post_init__` tự chuẩn hóa đơn vị tại `ivn/decision/model.py:46-50`)
  - `graft_type = "none"` hoặc `scenario.graft_type`
  - `graft_volume_mm3`:
    - Nếu `graft_type == "none"` → **`None`** (khớp `ivn/decision/model.py:38,52`, `ivn/cost.py:129`, `tests/contracts/test_de02_knowledge_base.py:33`).
    - Nếu `graft_type != "none"` → giá trị `planned_graft_volume_mm3` đo từ `planned_augmentation(...)`; nếu không đo được (hoặc `target_bone` là `None`) → **`None`** (KHÔNG đặt `0.0`).
  - `catalog_ref = item.catalog_ref` (bắt buộc khác `None`).

### 4.2. Bảng chuẩn hóa toàn bộ khóa `Candidate.metrics` (`dict[str, float | int | bool | None]`)

Mọi metric chưa đo được / ngoài FOV / mask rỗng / thiếu bảng giá đều mang giá trị **`None`** (JSON `null`, `ivn/decision/model.py:84-85`), **tuyệt đối không dùng `0.0`, `-1`, hay chuỗi `"safe"`**.

| Nhóm | Tên metric chuẩn (`Candidate.metrics`) | Kiểu | Đơn vị | Định nghĩa & Nguồn tính | Khi nào là `None` (fail-closed) |
|---|---|---|---|---|---|
| **Khoảng cách nguy cơ (thô)** | `clearance_canal_mm` | `float \| None` | LPS mm | `value_mm` từ `clearance_to_structure(..., structure_name="mandibular_canal")` (`ivn/geom/geometry.py:69-97`). `0.0` khi va chạm | `mandibular_canal` là `None` hoặc rỗng, hoặc implant ngoài FOV |
| **Khoảng cách nguy cơ (trừ sai số)** | `clearance_canal_effective_mm` | `float \| None` | LPS mm | `value_after_budget_mm = clearance_canal_mm - error_budget_mm` (`ivn/geom/geometry.py:102`); **âm khi va chạm và `error_budget_mm > 0`** | `clearance_canal_mm is None` |
| **Va chạm ống thần kinh** | `collision_canal` | `bool \| None` | bool | `collision` từ `clearance_to_structure` (gồm `surface_hit \| interior_overlap`, `ivn/geom/geometry.py:88-90`) | `clearance_canal_mm is None` |
| **Xoang hàm (thô)** | `clearance_sinus_mm` | `float \| None` | LPS mm | `value_mm` từ `clearance_to_structure` tới `maxillary_sinus` (`ivn/geom/geometry.py:69-97`) | `maxillary_sinus` là `None` hoặc rỗng (vd ca hàm dưới R46), hoặc ngoài FOV |
| **Xoang hàm (trừ sai số)** | `clearance_sinus_effective_mm` | `float \| None` | LPS mm | `clearance_sinus_mm - error_budget_mm` (`ivn/geom/geometry.py:102`) | `clearance_sinus_mm is None` |
| **Va chạm xoang** | `collision_sinus` | `bool \| None` | bool | `collision` tới `maxillary_sinus` | `clearance_sinus_mm is None` |
| **Chiều cao xương dưới xoang** | `residual_bone_height_mm` | `float \| None` | LPS mm | Chiều cao xương từ đỉnh sống hàm tới đáy xoang dọc trục tại tâm platform **theo mask `bone`** (không theo không khí nếu có niêm mạc dày, `I006.md:6`) | Không có `maxillary_sinus` (vd R46), điểm xuất phát ngoài xương/FOV, hoặc tia không gặp đáy xoang |
| **Chân răng kế cận (thô)** | `clearance_root_mm` | `float \| None` | LPS mm | `value_mm` từ `clearance_to_structure` tới `adjacent_roots` | `adjacent_roots` là `None` hoặc rỗng, hoặc ngoài FOV |
| **Chân răng kế cận (trừ sai số)** | `clearance_root_effective_mm` | `float \| None` | LPS mm | `clearance_root_mm - error_budget_mm` | `clearance_root_mm is None` |
| **Va chạm chân răng** | `collision_root` | `bool \| None` | bool | `collision` tới `adjacent_roots` | `clearance_root_mm is None` |
| **Thành xương ngoài** | `buccal_wall_mm` | `float \| None` | LPS mm | Min khoảng cách có dấu từ mặt trụ implant tới biên ngoài (`+bl_dir`) của `bone` qua mọi độ sâu `[0, length_mm]`. Âm nếu trụ lòi ra ngoài xương | Trục ngoài xương (`axis_in_bone=False`) ở bất kỳ độ sâu nào, ray chạm biên, hoặc ngoài FOV |
| **Thành xương trong** | `lingual_wall_mm` | `float \| None` | LPS mm | Min khoảng cách có dấu từ mặt trụ implant tới biên trong (`-bl_dir`) của `bone` qua mọi độ sâu `[0, length_mm]` | Như `buccal_wall_mm` |
| **Thành xương nhỏ nhất** | `min_bone_wall_mm` | `float \| None` | LPS mm | `min(buccal_wall_mm, lingual_wall_mm)` | Một trong hai là `None` |
| **Thành xương (trừ sai số)** | `min_bone_wall_effective_mm` | `float \| None` | LPS mm | `min_bone_wall_mm - error_budget_mm` | `min_bone_wall_mm is None` |
| **Bề rộng sống hàm min** | `min_ridge_width_mm` | `float \| None` | LPS mm | Min `width_mm` từ `width_profile` dọc `[0, length_mm]` (`ivn/geom/geometry.py:129-156`) | Bất kỳ độ sâu nào có `axis_in_bone=False` / `width_mm is None` (A4-01) |
| **Thiếu bề rộng max** | `max_width_deficit_mm` | `float \| None` | LPS mm | Max `deficit_mm` từ `width_deficit(..., D, min_wall_mm)` (`ivn/geom/geometry.py:159-166`) | `min_ridge_width_mm is None` |
| **Tỷ lệ ngập trong xương** | `bone_containment_ratio` | `float \| None` | `[0.0, 1.0]` | Tỷ lệ điểm mẫu bề mặt implant nằm trong `bone` (hoặc `bone \| target_bone` nếu có kịch bản ghép) | Điểm mẫu ngoài FOV |
| **Góc lệch trục phục hình** | `prosthetic_angle_deg` | `float` | độ (`deg`) | `angle_deg(plan.axis_lps, prosthetic.ideal_axis_lps)` (`ivn/knowledge/corrections.py:35-38`) | Không (luôn đo được khi có `ProstheticTarget`) |
| **Độ dời platform** | `platform_offset_mm` | `float` | LPS mm | `||plan.platform_lps - prosthetic.ideal_platform_lps||_2` (tương ứng `platform_shift_mm` trong `ivn/knowledge/corrections.py:47`) | Không |
| **Khoảng hở phục hình** | `prosthetic_space_mm` | `float \| None` | LPS mm | Khoảng hở phục hình tĩnh tới răng đối kháng do F08 truyền qua `ProstheticTarget.prosthetic_space_mm` | `ProstheticTarget` không có hoặc `prosthetic_space_mm is None` |
| **Thể tích ghép dự kiến** | `planned_graft_volume_mm3` | `float \| None` | mm³ | `0.0` nếu `graft_type=="none"`; ngược lại `planned_volume_mm3` từ `planned_augmentation(target_bone, bone)` (`ivn/geom/geometry.py:203-239`) | `graft_type != "none"` nhưng `target_bone` là `None` hoặc không đo được |
| **Độ nâng xoang dự kiến** | `sinus_lift_mm` | `float \| None` | LPS mm | `0.0` nếu không nâng xoang; nếu có `sinus_lift_*`, lấy `planned_sinus_elevation_mm` nếu bác sĩ chỉ định hoặc chiều sâu apex vượt qua đáy xoang dọc trục | Ca hàm trên cần đo xoang nhưng thiếu `maxillary_sinus` / `residual_bone_height_mm` là `None` |
| **Mức can thiệp phẫu thuật** | `intervention_level` | `int` | bậc rời rạc | Ánh xạ tất định từ `graft_type`: `"none"→0`, `"gbr"→1`, `"sinus_lift_crestal"→1`, `"sinus_lift_lateral"→2` (bổ sung theo bảng quy ước, không phải trọng số) | Không |
| **Chi phí ước tính** | `estimated_cost_vnd` | `int \| None` | VND | Tổng VND tất định theo `ivn.cost` (`load_price_catalog` + làm tròn lên đơn vị `0.5 cm³` bằng `Decimal(ROUND_CEILING)`, `ivn/cost.py:134`) | `cost_inputs is None`, item key thiếu trong bảng giá, hoặc cần ghép mà `planned_graft_volume_mm3 is None` |
| **Cờ ước lượng chi phí** | `cost_has_uncertain_components` | `bool \| None` | bool | `True` nếu có hạng mục vật liệu ghép (`graft_volume_cm3 > 0`, `ivn/cost.py:147,155`), ngược lại `False` | `estimated_cost_vnd is None` |
| **Thuộc catalog thật** | `in_catalog` | `bool` | bool | `True` khi `plan.catalog_ref` khác rỗng và thuộc danh mục đã duyệt; `False` nếu gọi `adapter` riêng lẻ với `catalog_ref=None` (planner chặn trước bằng `PlannerError`) | Không |
| **Sai số rời rạc hóa** | `discretization_uncertainty_mm` | `float` | LPS mm | `0.5 * max(volume.spacing)` (`ivn/geom/geometry.py:91,103`) | Không |

### 4.3. Đồng nhất với `DecisionConfig`, `test_de01`, và `ivn.knowledge.corrections`

- **Với `DecisionConfig` (`ivn/decision/model.py:94-155`):** Mọi `Constraint.metric` và `Objective.metric` trong cấu hình của bác sĩ phải dùng đúng tên cột **Tên metric chuẩn** ở Bảng §4.2.
- **Khác biệt với fixture thử nghiệm `tests/contracts/test_de01_decision_engine.py:20-24`:** Fixture `DE-01` dùng các tên rút gọn nội bộ của riêng bài test synthetic (`clearance_ian_mm`, `cost_mvnd`, `invasiveness`, `prosthetic_axis_dev_deg`). Khi chạy tích hợp qua `adapter.py` (`I019`) và `planner.py` (`A5-04`), tên chuẩn là `clearance_canal_mm` (hoặc `clearance_canal_effective_mm`), `estimated_cost_vnd`, `intervention_level`, `prosthetic_angle_deg`. (Nếu cần chạy lại fixture cũ của `DE-01`, `DecisionConfig` giữ nguyên khả năng đặt bất kỳ `metric` nào; planner chỉ xuất các khóa chuẩn ở §4.2).
- **Với `ivn.knowledge.corrections` (`ivn/knowledge/corrections.py:41-55`):** `ImplantPlan` đầu ra của planner giữ nguyên `platform_lps`, `axis_lps`, `diameter_mm`, `length_mm`, `implant_kind`, `graft_type`, `graft_volume_mm3` để khi bác sĩ hiệu chỉnh trên Slicer, `plan_deltas(ai_plan, approved_plan)` tính trực tiếp `platform_shift_mm`, `apex_shift_mm`, `axis_angle_deg`, và `graft_volume_mm3` mà không cần chuyển đổi trung gian.

---

## 5. Phép đo & ràng buộc hình học (kèm trích dẫn nguồn)

### 5.1. Clearance tới ống thần kinh / xoang / chân răng kế cận

- **Nguồn chuẩn:** `ivn/geom/geometry.py:54-126` (`implant_surface_points`, `clearance_to_structure`, `_structure_inside_implant`), `docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:212-218,261`.
- **Công thức:**
  1. Lấy mẫu điểm bề mặt khối trụ bao (thân + mặt trên platform + mặt đáy apex) với bước `surface_step_mm` (`ivn/geom/geometry.py:54-66`).
  2. Kiểm tra mọi điểm mẫu phải nằm trong `[0, shape-1]` theo `volume.lps_to_index(pts)` (`ivn/geom/geometry.py:83-86`). Nếu ra ngoài FOV → không đo (`None` ở tầng adapter/planner).
  3. Tính trường khoảng cách Euclid 3D theo spacing vật lý thật `(sz, sy, sx)` bằng `scipy.ndimage.distance_transform_edt(~structure, sampling=(sz, sy, sx))` (`ivn/geom/geometry.py:80-81`) trên ROI đã cắt (xem §8).
  4. Nội suy tuyến tính khoảng cách tại bề mặt implant (`order=1`, `ivn/geom/geometry.py:87`), kiểm tra chạm bề mặt (`order=0`, dòng 88) VÀ kiểm tra voxel cấu trúc nằm gọn **bên trong** thân trụ qua `_structure_inside_implant` (`ivn/geom/geometry.py:89,108-126`) để chống lỗi false-safe cho cấu trúc nhỏ.
  5. `half_voxel = 0.5 * max(vol.spacing)` (`ivn/geom/geometry.py:91`).
  6. Nếu `collision == True` → `measured = 0.0`; ngược lại `measured = max(0.0, float(d.min() - half_voxel))` (`ivn/geom/geometry.py:92`).
  7. Khoảng cách sau trừ ngân sách sai số: `effective = measured - error_budget_mm` (`ivn/geom/geometry.py:102`). Khi `collision == True` và `error_budget_mm > 0`, `effective = -error_budget_mm < 0`.

### 5.2. Thành xương ngoài/trong (`buccal_wall_mm`, `lingual_wall_mm`) & bề rộng sống hàm

- **Nguồn chuẩn:** `ivn/geom/geometry.py:129-166` (`width_profile`, `width_deficit`), `TASK_BOARD.md:34,55` (`A4-01`, `A4-03`), `docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:214-215`.
- **Định nghĩa trục độ sâu:** Với mỗi ứng viên có `length_mm = L`, tạo danh sách độ sâu dọc trục từ platform ($0$) tới apex ($L$):
  `depths = np.unique(np.append(np.arange(0.0, L, depth_sample_step_mm), L))`.
- **Định nghĩa thành xương hai phía (mở rộng theo A4-03):**
  - Chiếu `buccolingual_dir_lps` trực giao với trục thực tế `plan.axis_lps` của ứng viên (`ivn/geom/geometry.py:133-135`), đảm bảo dấu `+` luôn cùng nửa không gian với `buccolingual_dir_lps` gốc (chỉ xét góc $< 90^\circ$, tránh lật ngoài↔trong khi nghiêng trụ).
  - Tại mỗi độ sâu $z_d \in \text{depths}$, lấy tâm $\mathbf{c}(z_d) = \mathbf{p} + z_d\,\hat{a}_{\text{cand}}$ và lấy mẫu dọc tia $\mathbf{c}(z_d) + t\,\hat{b}_{\text{cand}}$ với $t \in [-\text{width\_max\_half\_mm}, +\text{width\_max\_half\_mm}]$, bước `width_step_mm`.
  - **Fail closed khi trục ngoài xương (sửa lỗi theo `A4-01`, `TASK_BOARD.md:34`):** Nếu voxel tại $t = 0$ không thuộc `bone` (`not vals[mid]`), trả `width_mm = None`, `buccal_mm = None`, `lingual_mm = None`, `axis_in_bone = False` (KHÔNG trả `0.0`).
  - Nếu `vals[mid]` là `True`: quét liên tiếp từ `mid` ra hai đầu `hi` (`+t`, phía buccal) và `lo` (`-t`, phía lingual/palatal). Nếu `lo == 0` hoặc `hi == len(vals) - 1` (chạm biên ray) → không đo được (`None` hoặc `GeometryError` tùy chế độ, xem §7).
  - Khoảng cách từ trục đến mặt xương ngoài: $w_{\text{buccal}}(z_d) = t_{\text{hi}} + 0.5\cdot \text{step\_mm}$; phía trong: $w_{\text{lingual}}(z_d) = -t_{\text{lo}} + 0.5\cdot \text{step\_mm}$; tổng bề rộng: $W(z_d) = w_{\text{buccal}}(z_d) + w_{\text{lingual}}(z_d)$.
  - Thành xương còn lại quanh bán kính trụ $R = D / 2$:
    $$\text{wall}_{\text{buccal}}(z_d) = w_{\text{buccal}}(z_d) - R, \qquad \text{wall}_{\text{lingual}}(z_d) = w_{\text{lingual}}(z_d) - R$$
    (giá trị âm biểu thị trụ nhô ra ngoài thành xương).
  - Tổng hợp theo ứng viên:
    - `buccal_wall_mm` = $\min_{z_d} \text{wall}_{\text{buccal}}(z_d)$ (nếu mọi $z_d$ đều đo được; ngược lại `None`).
    - `lingual_wall_mm` = $\min_{z_d} \text{wall}_{\text{lingual}}(z_d)$ (nếu mọi $z_d$ đều đo được; ngược lại `None`).
    - `max_width_deficit_mm` = $\max_{z_d} \max\big(0,\, D + 2\cdot\text{min\_wall\_mm} - W(z_d)\big)$ (`ivn/geom/geometry.py:165-166`).

### 5.3. Chiều cao xương dưới xoang (`residual_bone_height_mm`) — Ca R16

- **Nguồn chuẩn:** `outputs/agent_mailbox/to_carbon/I006.md:6` (`A2-03`), `docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:201,213`.
- **Quy tắc bắt buộc:** Phải đo trên **`bone` mask** (từ đỉnh sống hàm dọc theo trục ứng viên $\hat{a}_{\text{cand}}$ cho đến mặt tiếp giáp khoang xoang / niêm mạc xoang đã phân đoạn độc lập), **KHÔNG đo tới biên không khí** vì niêm mạc xoang dày không phải xương.
- Nếu `A2-04` (`ivn.sinus.residual_bone_height`) đã có, planner/adapter gọi trực tiếp hàm chuẩn đó trên `(bone, maxillary_sinus, sinus_mucosa, platform_lps, axis_lps, vol)`. Nếu điểm `platform_lps` nằm ngoài xương hoặc tia dọc trục không giao đáy xoang trong ROI → trả `None` (không trả `0.0`).

### 5.4. Góc lệch trục phục hình (`prosthetic_angle_deg`)

- **Nguồn chuẩn:** `ivn/knowledge/corrections.py:35-38` (`angle_deg`), `docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:246,262`.
- Dùng đúng hàm `ivn.knowledge.corrections.angle_deg(plan.axis_lps, prosthetic.ideal_axis_lps)`:
  $$\theta = \arccos\big(\operatorname{clip}(\hat{a}_{\text{plan}} \cdot \hat{a}_{\text{ideal}}, -1, 1)\big) \cdot \frac{180}{\pi} \in [0^\circ, 180^\circ]$$

### 5.5. Thiếu xương & Thể tích ghép dự kiến (`planned_graft_volume_mm3`)

- **Nguồn chuẩn:** `ivn/geom/geometry.py:169-239` (`rasterize_occupancy`, `planned_augmentation`), `docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md:274-289`.
- Với kịch bản `graft_type == "none"`: `ImplantPlan.graft_volume_mm3 = None`, `metrics["planned_graft_volume_mm3"] = 0.0` (chỉ khi `bone` mask hợp lệ).
- Với kịch bản `GraftScenario` do bác sĩ chỉ định (`"gbr"`, `"sinus_lift_crestal"`, `"sinus_lift_lateral"`):
  - Gọi `planned_augmentation(scenario.target_bone, masks.bone, volume, roi=scenario.roi)` (`ivn/geom/geometry.py:203-239`) trên ROI (không cấp phát mảng toàn volume, §8).
  - Gán cả `ImplantPlan.graft_volume_mm3 = aug_info["planned_volume_mm3"]` và `metrics["planned_graft_volume_mm3"] = aug_info["planned_volume_mm3"]`.
  - Mọi cảnh báo `not_a_biological_prediction: True` giữ nguyên ở `PlannerOutput.provenance` (`ivn/geom/geometry.py:237-238`).

### 5.6. Mão ảo, vị trí răng FDI & kiểm soát khung tọa độ IOS→CBCT

- **Xác thực răng FDI (`ProstheticTarget.site_fdi`):** Chỉ chấp nhận mã răng vĩnh viễn hợp lệ (`11..18, 21..28, 31..38, 41..48`). Nếu `site_fdi` thuộc hàm dưới (`31..48`) mà đầu vào chứa `GraftScenario` loại `"sinus_lift_*"` (hoặc ngược lại hàm trên `11..28` đi với kênh thần kinh bắt buộc) → raise `PlannerError` do mâu thuẫn giải phẫu.
- **Mesh mão ảo (`crown_vertices_lps`, `crown_faces`):** Nếu được truyền vào từ F08 (`A5-03`), phải là mesh hợp lệ ở hệ `CBCT_LPS` mm (đã kiểm đơn vị/tô-pô qua `ivn.mesh_qc` và biến đổi từ IOS sang CBCT bằng transform đã qua `ivn.frames.assert_rigid`, `ivn/frames.py:36-48`). Nếu mesh chứa NaN/Inf hoặc vi phạm `mesh_qc` → raise `PlannerError`.
- **Khoảng phục hình (`prosthetic_space_mm`):** Nếu F08 cung cấp, có thể phản ánh vào `Candidate.metrics["prosthetic_space_mm"]` (nếu không có → giữ `None`, không suy đoán từ không khí).

---

## 6. Nguyên tắc không ngưỡng lâm sàng mặc định (`THAM_SO_MO`)

Tuân thủ tuyệt đối `AGENTS.md:24` (Luật 6), `ivn/geom/geometry.py:5-6,74,162`, `ivn/decision/model.py:5-6`:

1. **Không hằng số lâm sàng mặc định trong code (`ivn/planner.py`, `ivn/decision/adapter.py`):**
   - `MeasurementConfig.min_wall_mm` → **Bắt buộc**, `THAM_SO_MO`, không có giá trị mặc định.
   - `MeasurementConfig.error_budget_mm` → **Bắt buộc**, `THAM_SO_MO`, không có giá trị mặc định.
   - `SearchGridConfig.apical_offsets_mm`, `buccolingual_offsets_mm`, `mesiodistal_offsets_mm`, `tilt_angles_deg`, `tilt_azimuths_deg` → **Bắt buộc** truyền vào tường minh, không đặt ngưỡng giới hạn lâm sàng (như "góc tối đa 15°") thành default trong module lõi.
   - Ngưỡng `clearance_canal`, `clearance_sinus`, `clearance_root`, `residual_bone_height`, `prosthetic_angle_deg` → **Chỉ nằm trong `DecisionConfig.constraints`** (đòi hỏi `source` khác rỗng và `approved_by` là bác sĩ, `ivn/decision/model.py:100,105,127-133`), **không nằm trong planner**.
2. **Phân tách rạch ròi tham số số học vs tham số lâm sàng:**
   - Các hằng số rời rạc hóa số học như `surface_step_mm = 0.1`, `width_step_mm = 0.05`, `width_max_half_mm = 15.0`, `depth_sample_step_mm = 1.0`, `affine_tol = 1e-4` được phép có giá trị mặc định kỹ thuật vì chỉ điều khiển độ mịn phép đo hình học (tương tự `ivn/geom/geometry.py:54,130`).
   - Mọi giá trị ví dụ dùng trong tài liệu này hoặc trong `tests/` phải ghi rõ nhãn **`SYNTHETIC / THAM_SO_MO — không phải ngưỡng lâm sàng`**.

---

## 7. Quy tắc Fail-Closed (Raise vs `None`)

Tuân thủ `AGENTS.md:23` (Luật 5), `ivn/decision/constraints.py:3-4,24-25`, `outputs/agent_mailbox/to_carbon/I019.md:12-13`:

### 7.1. Bảng quyết định Fail-Closed

| Tình huống lỗi | Ở `ivn.geom` | Ở `ivn.decision.adapter` (`I019`) | Ở `ivn.planner` (`A5-04`) | Lý do & Hệ quả |
|---|---|---|---|---|
| **Sai hệ quy chiếu / affine volume lỗi / `det <= 0`** | `IngestError` / `FrameError` | Raise `PlannerError` / `FrameError` | Raise `PlannerError` / `FrameError` | Không thể đo vật lý bằng mm nếu frame sai (`ivn/frames.py:36-48`) |
| **Mask lệch `affine` hoặc khác `shape` với `Volume`** (`A4-01`) | Raise `GeometryError` | Raise `GeometryError` (mặc định)* | Raise `PlannerError` / `GeometryError` | Lưới lệch làm mọi khoảng cách vô nghĩa (`TASK_BOARD.md:34`) |
| **`bone` mask là `None` hoặc rỗng (`not bone.data.any()`)** | Raise `GeometryError` | Metric xương (`buccal_wall_mm`, `lingual_wall_mm`, `min_bone_wall_mm`, `min_ridge_width_mm`, `max_width_deficit_mm`, `residual_bone_height_mm`) = `None` (hoặc raise) | **Raise `PlannerError`** | Không có xương hàm thì toàn bộ ca lập kế hoạch không hợp lệ |
| **Mask cấu trúc nguy cơ (`canal`/`sinus`/`adjacent_roots`) là `None` hoặc rỗng** | Raise `GeometryError` (`ivn/geom/geometry.py:78-79`) | Các metric của cấu trúc đó = **`None`** (KHÔNG `0.0`) | Các metric của cấu trúc đó = **`None`** (KHÔNG `0.0`) | Nếu `DecisionConfig` đòi hỏi cấu trúc đó, `decide()` tự loại toàn bộ ứng viên với lý do `"không tính được ..."` |
| **Implant (một phần hoặc toàn bộ) nằm ngoài FOV** | Raise `GeometryError` (`ivn/geom/geometry.py:85-86`) | Toàn bộ metric clearance/wall/containment bị ảnh hưởng = **`None`** | Các metric của pose đó = **`None`** (vẫn giữ pose trong list, không làm sập cả batch) | Pose ngoài FOV bị `decide()` loại, pose khác trong FOV vẫn đánh giá bình thường |
| **Trục implant nằm ngoài xương tại một độ sâu (`axis_in_bone=False`)** | `width_mm = None` (`A4-01`) | `buccal_wall_mm`, `lingual_wall_mm`, `min_bone_wall_mm`, `min_bone_wall_effective_mm`, `min_ridge_width_mm`, `max_width_deficit_mm` = **`None`** | Như `adapter` | Tránh báo sai thành xương = `0.0` khi trụ trượt hoàn toàn ra ngoài sống hàm |
| **Ray đo bề rộng chạm biên `±width_max_half_mm`** | Raise `GeometryError` (`ivn/geom/geometry.py:153-154`) | Các metric thành xương / bề rộng = **`None`** | Như `adapter` | Ray không tìm thấy bờ xương vỏ trong phạm vi lấy mẫu → không cắt cụt |
| **Catalog rỗng / `catalog_ref=None` / trùng mã / thiếu trường / chưa duyệt** | `Implant.catalog_ref=None` không được đề xuất (`ivn/geom/geometry.py:28`) | N/A (hoặc `in_catalog=False` nếu gọi riêng với `plan.catalog_ref=None`) | **Raise `PlannerError`** | Cấm sinh đề xuất từ trụ không có trong catalog thật đã duyệt |
| **`MeasurementConfig` thiếu `min_wall_mm` / `error_budget_mm` hoặc `approved_by` là AI** | Thiếu tham số bắt buộc → `TypeError` | **Raise `PlannerError` / `DecisionError`** | **Raise `PlannerError` / `DecisionError`** | Luật 6 (`AGENTS.md:24`): không có ngưỡng mặc định và AI không được duyệt |
| **`GraftScenario` có `indicated_by` là AI / rỗng** | N/A | N/A | **Raise `PlannerError`** | Luật 7 & §4.8: AI không tự chỉ định ghép xương |
| **`GraftScenario` hợp lệ nhưng `target_bone=None`** | N/A | `planned_graft_volume_mm3 = None`, `ImplantPlan.graft_volume_mm3 = None` | Như `adapter` | Chưa có mục tiêu bác sĩ vẽ → fail closed ở `decide()` |
| **`cost_inputs=None` hoặc thiếu item trong bảng giá** | N/A | `estimated_cost_vnd = None`, `cost_has_uncertain_components = None` | Như `adapter` | Không bịa giá (`0` hay phỏng đoán) |
| **Bảng giá hết hạn / chưa hiệu lực / đơn giá ≤ 0** | `CostError` (`ivn/cost.py:48-79`) | Raise `CostError` / `PlannerError` | **Raise `PlannerError` / `CostError`** | Chặn bảng giá hết hạn ngay đầu phiên |
| **Nổ tổ hợp lưới (`N_total > max_candidates`)** | N/A | N/A | **Raise `PlannerError`** | Bảo vệ RAM/CPU 16 GB trước khi chạy vòng lặp |
| **Tiết diện hình học `case_ref` có PII / sai regex** | N/A | N/A | **Raise `PlannerError`** | Khớp `_CASE_REF` trong `ivn/knowledge/store.py:29,63` |

> **\*Ghi chú đồng bộ cho `I019` (`adapter.py`) & `I019R`:**
> Trong `outputs/agent_mailbox/to_carbon/I019.md:12` và `I019R.md:7`, Lead viết ngắn gọn: *"mask rỗng / ngoài FOV / lưới lệch → metric None (không phải 0) và engine loại phương án"*, trong khi `AGENTS.md:23` và `TASK_BOARD.md:34` (`A4-01`) yêu cầu `lưới lệch → GeometryError`. Spec này thống nhất như sau để Lead chốt trước khi mở `I019`:
> - **`ivn.geom` (`A4-01`)** và **`ivn.planner` (`A5-04`)** **luôn raise `GeometryError` / `PlannerError`** khi lưới/affine lệch (vì toàn bộ bài toán lập kế hoạch bị vô hiệu).
> - **`ivn.decision.adapter.build_candidate`** mặc định kiểm tra `LabelMap` affine khớp `Volume.affine` (raise `GeometryError` khi lệch lưới), còn khi gặp **mask cấu trúc nguy cơ rỗng/None**, **trục ngoài xương**, hoặc **implant ngoài FOV** thì bắt `GeometryError` cục bộ để gán **`None`** cho các metric tương ứng — đảm bảo `decide()` loại phương án với `"không tính được <metric>"`. Nếu Lead muốn `build_candidate` cũng nuốt `GeometryError` lệch lưới thành toàn bộ metrics `None` khi gọi đơn lẻ ở `I019`, cần chốt một cờ hoặc nhánh tường minh khi duyệt SPEC này.

### 7.2. Ghi chú tích hợp với `ivn/cost.py`

Trong `ivn/cost.py:99-100`, `price_option(option, catalog)` bắt buộc `option["approved"] is True` (vì WP-13 thiết kế hàm đó cho phương án *đã* được bác sĩ duyệt ở bước F13/F14). Ở giai đoạn F09 (planner), các ứng viên **chưa được duyệt**.
Do đó, `adapter.py` / `planner.py` **KHÔNG được giả mạo `approved=True`** để lách gate của `price_option`, cũng **KHÔNG được copy-paste công thức làm tròn `0.5 cm³`** sang `adapter.py`. Yêu cầu kỹ thuật khi mở `I019`/`A5-04`:
- Tách (hoặc bổ sung trong `ivn/cost.py` khi Lead mở `I019`) một hàm dùng chung thuần tính toán như `compute_option_breakdown(items, graft_volume_cm3, catalog)` (không check `approved`), được gọi bởi cả `price_option(...)` (có gate `approved is True`) và `estimate_candidate_cost(...)` (trả `"approved": False`, giữ nguyên mọi fail-closed check về `version`, `VND`, `items`, `graft_volume_cm3 > 0`, `Decimal(ROUND_CEILING)`).
- Khi `graft_type == "none"` (hoặc `planned_graft_volume_mm3 == 0.0`), truyền `graft_volume_cm3 = None` vào hàm tính giá (tránh `CostError` ở `ivn/cost.py:127-130`).

---

## 8. Cross-platform & Ngân sách hiệu năng / bộ nhớ

Tuân thủ `ENVIRONMENT.md:14-22` và `TASK_BOARD.md:54` (`A4-02`):

1. **Tương thích Mac (dev) & Windows (máy trạm phòng khám):**
   - Chỉ dùng `numpy`, `scipy`, Python stdlib (`math`, `dataclasses`, `decimal`, `re`, `pathlib`). Không phụ thuộc PyTorch, CUDA, MPS, `pyobjc` hay Slicer API bên trong `ivn/planner.py` hoặc `ivn/decision/adapter.py`.
   - Mọi chuỗi JSON/ID an toàn UTF-8, `allow_nan=False` khi serialize (`Candidate.to_dict()` đổi `NaN -> None`, `ivn/decision/model.py:85`).
2. **Chống cấp phát mảng float toàn volume (`600³` ≈ 2.16×10⁸ voxel trên RAM 16 GB):**
   - **Bất biến bộ nhớ:** Tuyệt đối **KHÔNG** gọi `distance_transform_edt(~structure)` hay tạo mảng `float32`/`float64` kích thước `volume.data.shape` trong planner! (Một mảng `float64` `600³` tốn ~1.7 GB; chạy nhiều cấu trúc × nhiều ứng viên sẽ sập máy 16 GB).
   - **Chiến lược ROI Crop 1 lần cho cả batch (`MeasurementContext`):**
     1. Tính hộp bao LPS của **tất cả** ứng viên có thể sinh ra trong `SearchGridConfig` + `max(D/2)` + `max(L)`, cộng thêm phần bù `pad_mm = max(measurement.roi_padding_mm, measurement.width_max_half_mm, measurement.error_budget_mm) + 2.0 * max(volume.spacing)`.
     2. Chuyển 8 góc hộp bao sang chỉ số voxel `(lo_ijk, hi_ijk)` cắt bởi `[0, shape)`.
     3. **Kiểm tra an toàn biên ROI cho EDT:** Khi cắt mask `structure_roi = structure.data[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i]`:
        - Nếu `structure.data.any()` là `True`, nhưng `not structure_roi.any()` (tức cấu trúc nằm hoàn toàn ngoài hộp bao tìm kiếm đã đệm): không được báo `None` hay `0.0`! Thay vào đó, tính khoảng cách tối thiểu từ mặt ngoài hộp bao ứng viên tới hộp bao các voxel `True` của `structure` (hoặc mở rộng ROI bao gồm cả `bbox(structure)` khi `structure` nhỏ như ống thần kinh/xoang cục bộ; với ROI giới hạn chỉ tính EDT trên bbox tối thiểu `union(grid_bbox, nearest_structure_margin)`), hoặc dùng chỉ số trên lát cắt bao quanh tập điểm ứng viên + điểm gần nhất của `structure`.
        - **Đảm bảo toán học:** Mọi điểm mẫu implant nếu có `d_min_to_roi_wall < edt_roi(pt)` thì không bao giờ nhận giá trị sai vì hiệu ứng cắt biên ROI; hệ thống phải xác nhận `edt_roi(pt) <= dist_to_roi_boundary(pt)` (ngược lại mở rộng crop hoặc đo trực tiếp khoảng cách tới tập voxel cấu trúc ngoài ROI).
     4. EDT trên `structure_roi` chỉ chạy **đúng 1 lần** cho mỗi cấu trúc (`mandibular_canal`, `maxillary_sinus`, `adjacent_roots`) cho toàn bộ $N$ ứng viên trong batch.
     5. **Cache bề mặt trụ theo `(diameter_mm, length_mm)`:** Điểm mẫu bề mặt trong tọa độ trụ cục bộ `(0,0,0) -> (0,0,L)` chỉ tính 1 lần cho mỗi cặp `(D, L)` duy nhất trong catalog, rồi biến đổi cứng $R\,\mathbf{X}_{\text{local}} + \mathbf{p}$ cho từng pose.
     6. **Tính thể tích ghép trên ROI (`A4-02`):** Với `planned_augmentation`, chỉ trích khối con trong `bbox(target_bone | roi)` thay vì cấp phát `float32` toàn volume (`CURRENT_STATE.md:24,41`, `TASK_BOARD.md:54`).
3. **Ngân sách thực thi tham chiếu (Synthetic `600³`, Mac M1 16 GB & Windows x64 CPU):**
   - Với `N ≤ 500` ứng viên (vd 5 độ dài/đường kính × 100 pose), lượng RAM cấp phát thêm (đỉnh) của planner phải giữ ở mức **≤ 256 MB** (thực tế ROI `~150³` cho 3 cấu trúc chỉ tốn `< 100 MB` float64 EDT) và thời gian chạy thuần CPU trên synthetic phantom đạt mức vài giây (mức mục tiêu test hiệu năng A4-02/A5-04).

---

## 9. Ma trận Test Case cho `I019` (Adapter) và `A5-04` (Planner)

Mọi test hình học phải đối chiếu với **đáp án giải tích** (`AGENTS.md:21`). Các tham số ngưỡng dưới đây chỉ dùng cho test synthetic (`THAM_SO_MO`).

### 9.1. Nhóm 1 — Phantom giải tích hàm dưới R46 (`ivn/geom/phantom.py` + mở rộng chân răng kế cận)

| Mã TC | Mục tiêu | Thiết lập Phantom & Đầu vào (Synthetic) | Đáp án giải tích kỳ vọng | Phạm vi |
|---|---|---|---|---|
| **TC-R46-01** | Clearance ống thần kinh (pose chuẩn) | Phantom `ivn/geom/phantom.py:22-50`: `CREST_Z=-21`, `CANAL_Z=-37`, `CANAL_R=1.25`. Trụ `Ø4.0 × L10.0` tại `(0,0,-21)`, `axis=(0,0,-1)`, `error_budget_mm=1.0` | `clearance_canal_mm ≈ 4.75` (± `max(spacing)=0.4`), `clearance_canal_effective_mm ≈ 3.75`, `collision_canal=False` | `I019`, `A5-04` |
| **TC-R46-02** | Thành xương ngoài/trong & thiếu xương tại cổ | Như trên (`ridge_width(-21)=4.0`, `ridge_width(-27)=7.0`), `bl_dir=(1,0,0)`, `min_wall_mm=1.5`: thử `Ø4.0` vs `Ø3.0` | Với `Ø4.0`: `buccal_wall_mm ≈ 0.0`, `lingual_wall_mm ≈ 0.0`, `max_width_deficit_mm ≈ 3.0`. Với `Ø3.0`: `buccal_wall_mm ≈ 0.5`, `lingual_wall_mm ≈ 0.5`, `max_width_deficit_mm ≈ 2.0` (± `0.35`) | `I019`, `A5-04` |
| **TC-R46-03** | Bất đối xứng khi dịch lệch ngoài-trong | Dịch platform `db = +0.5 mm` (`+buccal`) với `Ø3.0`: tâm tại `x=+0.5` trong sống hàm rộng `4.0` (`[-2.0, +2.0]`) | `buccal_wall_mm` giảm `0.5 mm` (≈ `0.0`), `lingual_wall_mm` tăng `0.5 mm` (≈ `1.0`) — chứng minh không dùng `width/2` đối xứng | `I019`, `A5-04` |
| **TC-R46-04** | Clearance chân răng kế cận | Bổ sung 2 trụ chân răng tại `y = ±7.0 mm`, bán kính `2.0 mm` vào phantom R46; đặt trụ `Ø4.0` tại `y=0` | `clearance_root_mm ≈ 7.0 - 2.0 - 2.0 = 3.0 mm` (± `max(spacing)`) | `I019`, `A5-04` |
| **TC-R46-05** | Góc nghiêng phục hình (`prosthetic_angle_deg`) | Nghiêng trục $\theta = 15^\circ$ về phía ngoài (`phi = 0°`), `ideal_axis=(0,0,-1)` | `prosthetic_angle_deg == 15.0` (± `1e-6`), `platform_offset_mm == 0.0` (khi chỉ xoay quanh platform) | `I019`, `A5-04` |
| **TC-R46-06** | Kịch bản GBR vs không ghép | `graft_type="none"` vs `graft_type="gbr"` với `P.graft_region_fn` (`GT_AUG_MM3 = 72.0`, `ivn/geom/phantom.py:27,48-50`) | `"none"`: `ImplantPlan.graft_volume_mm3 is None`, `metrics["planned_graft_volume_mm3"] == 0.0`. `"gbr"`: `planned_graft_volume_mm3 ≈ 72.0` (sai số `<= 5%`) | `I019`, `A5-04` |
| **TC-R46-07** | Va chạm / cấu trúc nằm trong trụ | Trụ dài chạm ống (`apex z=-37`) hoặc voxel cấu trúc nằm lọt bên trong thân trụ (`test_geometry.py:123-130`) | `clearance_*_mm == 0.0`, `collision_* is True`, `clearance_*_effective_mm == -error_budget_mm < 0` | `I019`, `A5-04` |

### 9.2. Nhóm 2 — Phantom giải tích hàm trên R16 (Xoang hàm & Niêm mạc dày)

| Mã TC | Mục tiêu | Thiết lập Phantom & Đầu vào (Synthetic) | Đáp án giải tích kỳ vọng | Phạm vi |
|---|---|---|---|---|
| **TC-R16-01** | RBH khi có lớp niêm mạc xoang dày (`I006`) | Xương hàm trên `z ∈ [0, 7.0]` (1200), niêm mạc xoang dày `z ∈ (7.0, 10.0]`, khoang khí `z > 10.0`; `site_fdi=16`, `axis=(0,0,+1)` | `residual_bone_height_mm ≈ 7.0 mm` (KHÔNG phải `10.0 mm` tới biên khí!) | `I019`, `A5-04` |
| **TC-R16-02** | Phân biệt trụ ngắn trong xương vs trụ dài xuyên xoang | Trụ `L=5.0` (`apex z=5.0`) vs trụ `L=10.0` (`apex z=10.0`) tại `platform z=0` | `L=5.0`: `clearance_sinus_mm ≈ 2.0`, `collision_sinus=False`, `sinus_lift_mm=0.0`. `L=10.0`: `clearance_sinus_mm=0.0`, `collision_sinus=True`, `clearance_sinus_effective_mm < 0` | `I019`, `A5-04` |
| **TC-R16-03** | Kịch bản nâng xoang có bác sĩ chỉ định | `L=10.0` với `GraftScenario(graft_type="sinus_lift_lateral", indicated_by="dr-test", target_bone=..., planned_sinus_elevation_mm=4.0)` | `planned_graft_volume_mm3` khớp thể tích giải tích của khối nâng; `sinus_lift_mm == 4.0`; `intervention_level == 2`; `estimated_cost_vnd` gồm phí nâng xoang + số đơn vị `0.5 cm³` làm tròn lên | `I019`, `A5-04` |

### 9.3. Nhóm 3 — Fail-Closed & Truyền `None` (Adapter + Planner + Decision Engine)

| Mã TC | Điều kiện lỗi / thiếu dữ liệu | Hành vi kỳ vọng bắt buộc | Phạm vi |
|---|---|---|---|
| **TC-FC-01** | Mask cấu trúc nguy cơ (`mandibular_canal`, `maxillary_sinus`, hoặc `adjacent_roots`) rỗng (`all False`) | Metric tương ứng là **`None`** (KHÔNG `0.0`); khi đưa qua `decide(cands, cfg)` có ràng buộc cấu trúc đó → ứng viên bị loại với `"không tính được ..."` | `I019`, `A5-04` |
| **TC-FC-02** | Implant (một phần) ngoài FOV CBCT | Các metric clearance / wall bị ảnh hưởng là **`None`** (KHÔNG raise cả batch trong planner); `decide()` loại ứng viên đó | `I019`, `A5-04` |
| **TC-FC-03** | Trục implant nằm ngoài `bone` mask (`axis_in_bone=False`) | `buccal_wall_mm`, `lingual_wall_mm`, `min_bone_wall_mm`, `min_ridge_width_mm`, `max_width_deficit_mm` = **`None`** (KHÔNG `0.0`) | `I019`, `A5-04` |
| **TC-FC-04** | Mask cùng `shape` nhưng lệch `affine` (dịch 0.5 voxel hoặc đảo hướng) | Raise `GeometryError` / `PlannerError` (không đo trên lưới lệch!) | `I019`, `A5-04` |
| **TC-FC-05** | `bone` mask rỗng hoặc `None` | Raise `PlannerError` / `GeometryError` | `A5-04` |
| **TC-FC-06** | `CatalogItem.catalog_ref=None` / rỗng, catalog rỗng, trùng `catalog_ref`, hoặc `CatalogMetadata.approved_by` là `"ai"` / `"agent-*"` | Raise `PlannerError` | `A5-04` |
| **TC-FC-07** | `MeasurementConfig` thiếu `min_wall_mm` hoặc `error_budget_mm`, hoặc `approved_by` là `"claude"`/`"gemini"`/`""` | Raise `TypeError` / `PlannerError` / `DecisionError` | `I019`, `A5-04` |
| **TC-FC-08** | `GraftScenario` có `indicated_by="ai"`, hoặc `target_bone=None` | `indicated_by="ai"` → raise `PlannerError`; `target_bone=None` → `planned_graft_volume_mm3=None` & `ImplantPlan.graft_volume_mm3=None` | `A5-04` |
| **TC-FC-09** | `price_catalog` hết hạn / thiếu item / `cost_inputs=None` | Hết hạn → raise `CostError` / `PlannerError`; `cost_inputs=None` hoặc thiếu item → `estimated_cost_vnd=None` | `I019`, `A5-04` |
| **TC-FC-10** | Nổ tổ hợp (`N_total > max_candidates`) | Raise `PlannerError` tức thì trước khi cấp phát/đo | `A5-04` |

### 9.4. Nhóm 4 — Bất biến kiến trúc, LPS, Tất định & Hiệu năng

| Mã TC | Mục tiêu | Cách kiểm tra | Kỳ vọng bắt buộc | Phạm vi |
|---|---|---|---|---|
| **TC-INV-01** | Bất biến không xếp hạng & không lọc ngầm | Chạy planner trên catalog gồm cả trụ đạt (`Ø3.5×8`) lẫn trụ chạm ống (`Ø4.0×14`) và trụ thiếu bản xương | Planner trả về **đầy đủ** cả ứng viên vi phạm lẫn đạt, không xếp theo điểm; chỉ sau khi gọi `decide(cands, cfg)` mới tách `rejected` và `fronts[0]` (Pareto) | `A5-04` |
| **TC-INV-02** | Tất định không dùng seed | Chạy `plan_candidates(inp)` 2 lần liên tiếp | `[c.to_dict() for c in out1] == [c.to_dict() for c in out2]`, `id` duy nhất 100%, không lặp pose ở `tilt=0°` | `A5-04` |
| **TC-INV-03** | Bất biến hướng thu nhận DICOM LPS | Chạy trên cùng phantom với `row_dir=(-1,0,0), col_dir=(0,1,0)` (lật trục thu nhận như `tests/geom/test_geometry.py:86-91`) | Cùng danh sách `Candidate.id`, độ lệch khoảng cách/bề rộng giữa 2 lần chạy `<= 0.2 mm` (sai số rời rạc hóa) | `I019`, `A5-04` |
| **TC-INV-04** | Khớp nội bộ `adapter` → `decide` → `KnowledgeBase` | Đưa đầu ra `plan_candidates` qua `decide(cands, cfg)` rồi `KnowledgeBase.record_proposal(...)` (`ivn/knowledge/store.py:61-72`) | Serialize JSON hợp lệ (`allow_nan=False`), không lỗi schema, `NaN`/`None` được reject fail-closed ở `decide()` | `I019`, `A5-04` |
| **TC-INV-05** | Kiểm soát bộ nhớ ROI | Tạo `Volume` lớn thưa (vd `512×512×400` mô phỏng `~10⁸` voxel với mảng `int16`/`bool` hoặc kiểm tra peak allocation qua `tracemalloc`) và chạy 200 ứng viên | Peak RAM cấp phát bởi planner/adapter không tỷ lệ với `N_candidates * full_volume_float64` (giữ ở quy mô ROI nhỏ `<< 256 MB`) | `A5-04` |
