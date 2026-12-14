"""Single-tooth drafts for Slicer. Only the UI thread should consume results.

Bind set_context to case and FDI changes, cancel to clearing the selection,
and close to module cleanup. Workers do not access MRML or ReviewGraph.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event, RLock
from typing import Optional

import numpy as np

from ivn.seg_runner import check_cancelled
from ivn.tooth_isolate import ToothIsolation, ToothIsolationError, isolate_tooth, validate_target


def tooth_measurements(tooth: ToothIsolation) -> dict:
    """JSON-compatible review metrics. A missing cervical waist stays null."""
    return dict(
        frame="CBCT_LPS", units="mm", target_fdi=tooth.target_fdi, jaw=tooth.jaw,
        status=tooth.status, review_status=tooth.review_status,
        requires_doctor_confirmation=tooth.requires_doctor_confirmation,
        volume_mm3=tooth.volume_mm3, mesh_volume_mm3=tooth.mesh_volume_mm3,
        enclosed_void_mm3=tooth.enclosed_void_mm3,
        axis_lps=tooth.axis_lps.tolist(), apex_lps=tooth.apex_lps.tolist(),
        crown_tip_lps=tooth.crown_tip_lps.tolist(),
        neck_lps=None if tooth.neck_lps is None else tooth.neck_lps.tolist(),
        neck_method=tooth.neck_method, mesh_method=tooth.mesh_method,
        n_components=tooth.n_components, euler_characteristic=tooth.euler_characteristic,
        self_intersections=tooth.self_intersections,
        warning_vi=("Ước lượng từ mask. Kiểm tra răng dính nhãn, FDI và trục. "
                    "Mốc cổ ước lượng theo tiếp xúc xương hoặc eo hình học. Cần bác sĩ xác nhận."),
    )


class ToothSegStep:
    """One live draft per selection, including when a previous runner ignores cancellation."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tooth")
        self._lock = RLock()
        self._context = None
        self._stop = Event()
        self._future: Optional[Future] = None
        self._result: Optional[ToothIsolation] = None
        self._closed = False

    def cancel(self) -> None:
        with self._lock:
            self._stop.set()
            self._result = None
            pending, self._future = self._future, None
            if pending is not None:
                pending.cancel()

    def set_context(self, case_id: str, target_fdi: int, jaw: str) -> None:
        """Invalidate even on an invalid new selection (e.g. a cleared FDI)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Tooth step is closed")
            try:
                if not isinstance(case_id, str) or not case_id.strip():
                    raise ToothIsolationError("A case identifier is required")
                context = (case_id, validate_target(target_fdi, jaw), jaw)
            except ToothIsolationError:
                self.cancel()
                self._context = None
                raise
            if self._context != context:
                self.cancel()
                self._context = context

    def submit(self, *, case_id: str, target_fdi: int, jaw: str, affine_lps_mm,
               seed_lps, labels=None, instances=None, instance_fdi=None,
               occlusal_direction_lps=None, runner_fn=None) -> Future:
        """Snapshot the grid and clicks before handing control back to Slicer."""
        with self._lock:
            self.set_context(case_id, target_fdi, jaw)
            self.cancel()
            stop = self._stop = Event()
            args = dict(
                labels=None if labels is None else np.array(labels, copy=True),
                instances=None if instances is None else np.array(instances, copy=True),
                instance_fdi=None if instance_fdi is None else dict(instance_fdi),
                affine_lps_mm=np.array(affine_lps_mm, copy=True),
                seed_lps=np.array(seed_lps, copy=True), target_fdi=target_fdi, jaw=jaw,
                occlusal_direction_lps=(None if occlusal_direction_lps is None
                                        else np.array(occlusal_direction_lps, copy=True)),
                runner_fn=runner_fn, cancel_requested=stop.is_set,
            )

            def work():
                tooth = isolate_tooth(**args)
                with self._lock:
                    # Each submission owns its event, even for A -> B -> A.
                    check_cancelled(stop.is_set)
                    self._result = tooth
                return tooth

            self._future = self._executor.submit(work)
            return self._future

    @property
    def result(self) -> Optional[ToothIsolation]:
        with self._lock:
            return self._result

    def measurements(self) -> Optional[dict]:
        with self._lock:
            return None if self._result is None else tooth_measurements(self._result)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
