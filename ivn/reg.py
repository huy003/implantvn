"""F07 — Hợp đồng đăng ký cứng IOS -> CBCT trong hệ tọa độ chuẩn CBCT_LPS (mm).

TRẠNG THÁI HIỆN TẠI: STUB HỢP ĐỒNG (WP A3-02 / I004).
KHÔNG implement thuật toán ở đây — phần cài đặt thuộc WP A3-03 (I013) sau khi
Technical Lead duyệt hợp đồng này và bộ test ``tests/contracts/test_wp07_reg.py``.

Quy ước bắt buộc (AGENTS.md & I008):
1. **Hệ tọa độ duy nhất:** Đầu ra ``transform_ios_to_cbct`` biểu diễn phép biến đổi
   cứng thuận (forward point transform) đưa điểm từ không gian IOS về ``CBCT_LPS``
   (mm): ``p_cbct_lps = ivn.frames.apply(transform_ios_to_cbct, p_ios)``.
   Mọi chuyển đổi ``RAS <-> LPS`` (vd khi đọc file ``.mrk.json`` hoặc giao tiếp
   với 3D Slicer) BẮT BUỘC đi qua ``ivn.frames``; cấm tuyệt đối tự nhân ``-1``
   lên tọa độ ở bất kỳ nơi nào trong module này.
2. **Bất biến SE(3):** ``transform_ios_to_cbct`` phải là ma trận 4x4 trực chuẩn
   thuận tay phải (``det(R) = +1``) và phải vượt qua ``ivn.frames.assert_rigid``.
3. **Không ngưỡng lâm sàng mặc định (``THAM_SO_MO``):** Mọi ngưỡng cổng chất lượng
   trong :class:`RegistrationConfig` đều là trường BẮT BUỘC không có giá trị mặc
   định — phải được nạp từ cấu hình đã có bác sĩ / Technical Lead duyệt.
4. **Fail closed (từ chối an toàn khi nghi ngờ):**
   - Đầu vào rỗng, ``NaN``/``Inf``, sai shape, lệch số lượng cặp landmark, cấu hình
     âm/không hợp lệ -> raise :class:`RegistrationError`.
   - Phản chiếu gương (``det < 0``), lệch tỷ lệ hoặc sai đơn vị (m/mm, inch/mm,
     µm/mm, hoặc scale tinh vi như ``1.15×``), quá ít răng tham chiếu, landmark
     thẳng hàng / suy biến (``spread_ratio`` thấp), fitness ICP thấp, drift hoặc
     surface RMS hoặc held-out TRE vượt ngưỡng -> cổng thất bại (``gate.passed = False``
     kèm tên cổng trong ``gate.failed_gates``; riêng phản chiếu có thể trả ``gate.passed=False``
     hoặc raise :class:`RegistrationError`, tuyệt đối không bao giờ cho ``gate.passed=True``).
   - Thiếu giá trị đo (vd không có ``eval_landmarks_*``) -> trả ``None``, KHÔNG
     bao giờ thay bằng ``0.0``.
5. **Bài học từ kiểm toán AREG_IOSCBCT (I008):**
   - Nếu đầu vào CBCT là :class:`ivn.geom.dicom_io.Volume`, cần cắt ROI quanh hộp
     bao landmark trước khi trích bề mặt (giới hạn RAM 16 GB, ENVIRONMENT.md §2.8),
     chống nhiễu tia kim loại (>3000 HU) khi ước lượng bề mặt men răng và chạy ICP.
   - ICP point-to-plane cần lọc đối ứng theo hướng pháp tuyến và thử cả hai chiều
     cuốn tam giác (``sign ∈ {+1, -1}``) để xử lý lưới IOS có chiều cuốn đảo ngược
     (``invert_winding=True``) mà không khóa nhầm hàm đối diện.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ivn.geom.dicom_io import Volume


class RegistrationError(Exception):
    """Lỗi fail-closed khi dữ liệu đầu vào hoặc phép đăng ký không hợp lệ."""


@dataclass(frozen=True)
class RegistrationConfig:
    """Tham số cổng kiểm định chất lượng registration — TẤT CẢ đều BẮT BUỘC.

    Mọi ngưỡng dưới đây là ``THAM_SO_MO`` (không đặt mặc định trong code); phải
    được cung cấp tường minh từ cấu hình lâm sàng đã được bác sĩ / Lead duyệt.

    Attributes:
        max_heldout_tre_mm: Ngưỡng tối đa cho Target Registration Error (RMS, mm)
            trên tập landmark giữ lại (``eval_landmarks_*`` không dùng để fit).
        max_surface_rms_mm: Ngưỡng tối đa cho sai số bề mặt RMS (mm) sau ICP.
        min_icp_fitness: Tỷ lệ điểm khớp hợp lệ tối thiểu trong ICP (``[0, 1]``).
        max_landmark_drift_mm: Độ trôi tối đa cho phép (mm) của ``fit_landmarks``
            sau tinh chỉnh ICP so với bước khởi tạo landmark.
        min_landmark_pairs: Số cặp landmark tối thiểu để khởi tạo đăng ký (≥ 3,
            khuyến nghị ≥ 4 khi có lọc ngoại lai).
        min_landmark_spread_ratio: Tỷ số độ trải SVD tối thiểu (``σ₂ / σ₁``) của
            tập landmark nhằm phát hiện bộ điểm gần thẳng hàng / suy biến.
        max_scale_deviation: Độ lệch tỷ lệ đẳng hướng đối xứng tối đa so với ``1.0``
            theo công thức ``max(estimated_scale, 1.0 / estimated_scale) - 1.0 <= max_scale_deviation``
            (với ``estimated_scale = d_cbct / d_ios``), chặn đồng thời sai đơn vị
            (vd m/mm ``~1000``, inch/mm ``~25.4``, µm/mm ``~0.001``) lẫn méo tỷ lệ (``1.15×``).
        min_reference_teeth: Số răng tham chiếu tối thiểu có mặt trên cung hàm
            để cho phép đăng ký tự động an toàn.
    """

    max_heldout_tre_mm: float
    max_surface_rms_mm: float
    min_icp_fitness: float
    max_landmark_drift_mm: float
    min_landmark_pairs: int
    min_landmark_spread_ratio: float
    max_scale_deviation: float
    min_reference_teeth: int


@dataclass(frozen=True)
class GateReport:
    """Kết quả tổng hợp các cổng kiểm định an toàn (fail-closed)."""

    passed: bool
    failed_gates: tuple[str, ...]
    metrics: dict[str, float | int | bool | None]


@dataclass(frozen=True)
class RegistrationResult:
    """Kết quả trả về từ :func:`register_ios_to_cbct`.

    Attributes:
        transform_ios_to_cbct: Ma trận biến đổi cứng 4x4 từ IOS sang ``CBCT_LPS``
            (mm), luôn được kiểm chứng qua ``ivn.frames.assert_rigid``.
        heldout_tre_mm: Sai số RMS (mm) trên ``eval_landmarks_*`` giữ lại; là
            ``None`` nếu không truyền ``eval_landmarks_*`` (không bao giờ trả ``0.0``).
        surface_rms_mm: Sai số khoảng cách bề mặt RMS (mm) sau ICP, hoặc ``None``
            nếu không tính được.
        icp_fitness: Tỷ lệ điểm khớp hợp lệ (``[0, 1]``), hoặc ``None`` nếu không tính được.
        landmark_drift_mm: Độ thay đổi/trôi RMS landmark sau ICP (mm), hoặc ``None``.
        estimated_scale: Tỷ lệ kích thước ước lượng theo chiều **CBCT / IOS**
            (``s = d_cbct / d_ios``, hệ số Umeyama ``p_cbct ≈ s * R @ p_ios + t``;
            kỳ vọng ``≈ 1.0``; nếu IOS theo mét còn CBCT theo mm thì ``s ≈ 1000.0``,
            nếu IOS nhân ``1.15`` thì ``s ≈ 1/1.15 ≈ 0.8696``), hoặc ``None`` nếu
            không tính được.
        det_rotation: Định thức phép xoay trực giao không ràng buộc từ cặp landmark
            (kỳ vọng ``+1.0``; giá trị âm ``≈ -1.0`` phát hiện phản chiếu gương).
        gate: Báo cáo chi tiết các cổng kiểm định an toàn (:class:`GateReport`).
        frame: Hệ tọa độ đầu ra — bắt buộc là ``"CBCT_LPS"``.
    """

    transform_ios_to_cbct: np.ndarray
    heldout_tre_mm: float | None
    surface_rms_mm: float | None
    icp_fitness: float | None
    landmark_drift_mm: float | None
    estimated_scale: float | None
    det_rotation: float
    gate: GateReport
    frame: str = "CBCT_LPS"


def evaluate_registration_gates(
    *,
    config: RegistrationConfig,
    det_rotation: float,
    estimated_scale: float | None,
    landmark_pairs: int,
    landmark_spread_ratio: float | None,
    icp_fitness: float | None,
    surface_rms_mm: float | None,
    landmark_drift_mm: float | None,
    heldout_tre_mm: float | None = None,
    reference_tooth_count: int | None = None,
    require_heldout_tre: bool = False,
    icp_converged: bool | None = None,
) -> GateReport:
    """Đánh giá toàn bộ cổng chất lượng registration theo chính sách fail-closed.

    Hợp đồng kiểm tra cho WP A3-03:
    - Kiểm tra tính hợp lệ của ``config`` (không nhận ``bool``, mọi ngưỡng hữu hạn,
      không âm, ``0 < min_icp_fitness <= 1``, ``min_landmark_pairs >= 3``,
      ``0 < min_landmark_spread_ratio <= 1``, ``min_reference_teeth >= 1``) -> sai
      raise :class:`RegistrationError`.
    - Chặn phản chiếu / mất trực chuẩn: ``det_rotation`` phải hữu hạn và thỏa
      ``det_rotation > 0`` và ``|det_rotation - 1| <= 1e-4``.
    - Chặn sai tỷ lệ / sai đơn vị (đối xứng theo chiều ``s = d_cbct / d_ios``):
      ``estimated_scale is None`` hoặc không hữu hạn hoặc ``estimated_scale <= 0``
      hoặc ``max(estimated_scale, 1.0 / estimated_scale) - 1.0 > config.max_scale_deviation``.
    - Chặn thiếu landmark hoặc thẳng hàng: ``landmark_pairs < config.min_landmark_pairs``
      hoặc ``landmark_spread_ratio is None`` hoặc không hữu hạn hoặc
      ``landmark_spread_ratio < config.min_landmark_spread_ratio``.
    - Chặn thiếu răng tham chiếu: khi ``reference_tooth_count is not None`` và
      ``reference_tooth_count < config.min_reference_teeth``.
    - Chặn ICP kém chất lượng / trôi landmark / không hội tụ: kiểm tra
      ``icp_fitness`` hữu hạn và ``>= config.min_icp_fitness``,
      ``surface_rms_mm`` hữu hạn và ``<= config.max_surface_rms_mm``,
      ``landmark_drift_mm`` hữu hạn và ``<= config.max_landmark_drift_mm``,
      và ``icp_converged`` khác ``False`` (nếu truyền).
    - Chặn TRE trên landmark giữ lại: khi ``heldout_tre_mm is not None`` thì phải
      hữu hạn và ``<= config.max_heldout_tre_mm`` (KHÔNG cho phép ``surface_rms_mm``
      thấp che lấp ``heldout_tre_mm`` cao); nếu ``require_heldout_tre=True`` mà
      ``heldout_tre_mm is None`` thì fail closed.
    - Mọi tham số ``None`` / ``NaN`` / ``Inf`` trên các metric bắt buộc đều fail closed.
    """
    raise NotImplementedError("WP A3-03 (ivn/reg.py) not implemented yet")


def register_ios_to_cbct(
    ios_vertices: np.ndarray,
    ios_faces: np.ndarray,
    cbct_volume_or_surface: Volume | tuple[np.ndarray, np.ndarray],
    *,
    fit_landmarks_ios: np.ndarray,
    fit_landmarks_cbct: np.ndarray,
    config: RegistrationConfig,
    eval_landmarks_ios: np.ndarray | None = None,
    eval_landmarks_cbct: np.ndarray | None = None,
    reference_tooth_count: int | None = None,
) -> RegistrationResult:
    """Đăng ký cứng (rigid SE(3)) lưới IOS vào CBCT trong hệ tọa độ ``CBCT_LPS`` (mm).

    Hợp đồng vào/ra cho WP A3-03:
    - ``ios_vertices`` ``(N, 3)`` float, ``ios_faces`` ``(M, 3)`` int: kiểm tra
      tính hữu hạn (không ``NaN``/``Inf``) và không rỗng; vi phạm -> raise
      :class:`RegistrationError`.
    - ``cbct_volume_or_surface``: chấp nhận :class:`ivn.geom.dicom_io.Volume`
      (đã ở hệ ``CBCT_LPS`` mm) hoặc tuple ``(cbct_vertices, cbct_faces)`` trong
      ``CBCT_LPS`` (mm). Nếu rỗng, ``NaN``/``Inf``, sai shape hoặc chỉ số đỉnh vượt
      biên -> raise :class:`RegistrationError`. Nếu là ``Volume``, phải cắt ROI trước
      khi trích bề mặt (tuân thủ ENVIRONMENT.md §2.8) và chống nhiễu kim loại (>3000 HU).
    - ``fit_landmarks_ios``, ``fit_landmarks_cbct``: các mảng ``(K, 3)`` hữu hạn,
      cùng số điểm ``K`` và cùng thứ tự cặp; lệch shape/số cặp hoặc cấu hình ``config``
      không hợp lệ -> raise :class:`RegistrationError`.
    - ``eval_landmarks_ios``, ``eval_landmarks_cbct``: phải cùng là ``None`` hoặc cùng
      được truyền với shape ``(K_eval, 3)`` khớp nhau và hữu hạn; chỉ truyền một phía
      hoặc lệch số điểm -> raise :class:`RegistrationError`. TUYỆT ĐỐI không dùng
      ``eval_landmarks_*`` trong tối ưu/fitting (kết quả ``transform_ios_to_cbct``
      phải bất biến khi bỏ trống ``eval_landmarks_*``).
    - Quy trình tối thiểu khi implement (A3-03):
      1. Ước lượng ``estimated_scale`` và kiểm định phản chiếu (``det_rotation``
         từ căn chỉnh trực giao không ràng buộc) + độ trải SVD của landmark.
      2. Tiền căn chỉnh cứng (Kabsch / Umeyama có loại outlier kiểu leave-one-out
         khi đủ cặp điểm) chỉ dùng ``fit_landmarks_*`` (TUYỆT ĐỐI không dùng
         ``eval_landmarks_*`` vào tối ưu).
      3. Tinh chỉnh ICP point-to-plane (thuần numpy + scipy ``cKDTree``) thử cả hai
         chiều pháp tuyến (``sign ∈ {+1, -1}``) để chịu được lưới bị đảo chiều cuốn
         (``invert_winding=True``), có lọc hướng pháp tuyến và kháng ngoại lai kim loại.
      4. Kiểm chứng ma trận tổng ``T_ios_to_cbct`` qua ``ivn.frames.assert_rigid``.
      5. Tính ``heldout_tre_mm`` (RMS khoảng cách Euclidean trên ``eval_landmarks_*``
         nếu có, ngược lại là ``None``) và chạy :func:`evaluate_registration_gates`.
    - Chính sách fail-closed:
      - Dữ liệu rỗng / ``NaN`` / ``Inf`` / sai shape / tham số ``config`` phi lý
        -> raise :class:`RegistrationError`.
      - Vi phạm cổng chất lượng (phản chiếu, sai scale/đơn vị, thiếu răng,
        landmark thẳng hàng, fitness thấp, drift/RMS/TRE vượt ngưỡng) -> trả
        :class:`RegistrationResult` với ``gate.passed=False`` và ``gate.failed_gates``
        khác rỗng (riêng trường hợp phản chiếu ``det < 0`` có thể trả ``gate.passed=False``
        hoặc raise :class:`RegistrationError`).
    """
    raise NotImplementedError("WP A3-03 (ivn/reg.py) not implemented yet")
