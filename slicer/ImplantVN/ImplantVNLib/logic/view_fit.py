"""Fit 3D camera + 2D slice views sau khi nạp ca (cần Slicer; import lười, an toàn khi gọi ngoài Slicer)."""
from __future__ import annotations

from typing import Any, Iterable, List, Optional, Sequence

SLICE_VIEWS = ("Red", "Yellow", "Green")


def merge_bounds(boxes: Iterable[Optional[Sequence[float]]]) -> Optional[List[float]]:
    """Gộp các hộp (xmin,xmax,ymin,ymax,zmin,zmax); bỏ hộp rỗng/không hợp lệ. Thuần Python (có test)."""
    out: Optional[List[float]] = None
    for b in boxes:
        if b is None or len(b) != 6:
            continue
        if not all(b[i] <= b[i + 1] for i in (0, 2, 4)):
            continue
        if out is None:
            out = [float(x) for x in b]
        else:
            for i in (0, 2, 4):
                out[i] = min(out[i], float(b[i]))
                out[i + 1] = max(out[i + 1], float(b[i + 1]))
    return out


def _node_bounds(node: Any) -> Optional[List[float]]:
    getter = "GetRASBounds" if hasattr(node, "GetRASBounds") else "GetBounds"  # RAS: kể cả node có transform cha
    if node is None or not hasattr(node, getter):
        return None
    b = [0.0] * 6
    getattr(node, getter)(b)
    return b


def fit_views(volume_node: Any = None, arch_nodes: Sequence[Any] = (), *, four_up: bool = True) -> dict:
    """Đặt layout 4 khung (một lần), canh Red/Yellow/Green theo volume, đưa camera 3D vào giữa vòng răng.

    Trả về dict kết quả (bounds dùng để canh, các khung đã reset) để script chụp/test kiểm tra.
    """
    import slicer  # type: ignore

    result: dict = {"bounds": None, "slice_views": [], "view3d": False}
    lm = slicer.app.layoutManager()
    if lm is None:
        return result
    if four_up and lm.layout != slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView:
        lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    if volume_node is not None:
        slicer.util.setSliceViewerLayers(background=volume_node, fit=False)
    for name in SLICE_VIEWS:
        sw = lm.sliceWidget(name)
        if sw is None:
            continue
        logic = sw.sliceLogic()
        logic.FitSliceToAll()  # ResetFieldOfView + canh theo volume nền
        logic.GetSliceNode().UpdateMatrices()
        result["slice_views"].append(name)
    arch = merge_bounds(_node_bounds(n) for n in arch_nodes)
    bounds = arch or merge_bounds([_node_bounds(volume_node)])
    result["bounds"] = bounds
    w3 = lm.threeDWidget(0)
    if w3 is not None:
        view = w3.threeDView()
        view.resetFocalPoint()
        if bounds is not None:
            import ctk  # type: ignore

            view.lookFromAxis(ctk.ctkAxesWidget.Anterior)
            ren = view.renderWindow().GetRenderers().GetFirstRenderer()
            ren.ResetCamera(*bounds)
            cx, cy, cz = ((bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, (bounds[4] + bounds[5]) / 2)
            cam = ren.GetActiveCamera()
            cam.SetFocalPoint(cx, cy, cz)
            cam.Dolly(1.2)  # vòng răng chiếm ~60% khung 3D
            ren.ResetCameraClippingRange()
        else:
            view.resetCamera()
        view.forceRender()
        result["view3d"] = True
    slicer.app.processEvents()
    return result
