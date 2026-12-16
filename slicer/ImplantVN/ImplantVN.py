"""3D Slicer >= 5.8 ScriptedLoadableModule entry point for ImplantVN (WP-03).

Imports cleanly both INSIDE 3D Slicer (where ``slicer``, ``qt``, ``vtk``,
``ctk`` exist) and OUTSIDE Slicer (under pure Python / ``pytest``) via guarded
imports. Zero geometry, decision, or cost calculations reside in this file.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union


def _ensure_paths() -> Path:
    """Resolve repo root and extension directory via ``pathlib.Path``."""
    ext_dir = Path(__file__).resolve().parent
    if str(ext_dir) not in sys.path:
        sys.path.insert(0, str(ext_dir))

    env_root = os.environ.get("IMPLANTVN_ROOT", "").strip()
    if env_root:
        candidate = Path(env_root).expanduser().resolve()
        if (candidate / "ivn" / "__init__.py").is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return candidate

    for parent in ext_dir.parents:
        if (parent / "ivn" / "__init__.py").is_file():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    return ext_dir.parents[1] if len(ext_dir.parents) > 1 else ext_dir


_REPO_ROOT = _ensure_paths()

try:
    import ctk  # type: ignore  # noqa: F401
    import qt  # type: ignore  # noqa: F401
    import slicer  # type: ignore
    import vtk  # type: ignore  # noqa: F401
    from slicer.i18n import tr as _, translate  # type: ignore
    from slicer.ScriptedLoadableModule import (  # type: ignore
        ScriptedLoadableModule,
        ScriptedLoadableModuleLogic,
        ScriptedLoadableModuleTest,
        ScriptedLoadableModuleWidget,
    )
    from slicer.util import VTKObservationMixin  # type: ignore

    _HAS_SLICER = True
except ImportError:
    slicer = None  # type: ignore
    qt = None  # type: ignore
    vtk = None  # type: ignore
    ctk = None  # type: ignore
    _HAS_SLICER = False

    def _(text: str) -> str:
        return text

    def translate(_context: str, text: str) -> str:
        return text

    class ScriptedLoadableModule:  # type: ignore[no-redef]
        def __init__(self, parent: Any = None) -> None:
            self.parent = parent

    class ScriptedLoadableModuleWidget:  # type: ignore[no-redef]
        def __init__(self, parent: Any = None) -> None:
            self.parent = parent
            self.layout: Any = None

        def setup(self) -> None:
            pass

    class ScriptedLoadableModuleLogic:  # type: ignore[no-redef]
        def __init__(self, parent: Any = None) -> None:
            self._param_node: Any = None

        def getParameterNode(self) -> Any:
            return self._param_node

    class ScriptedLoadableModuleTest:  # type: ignore[no-redef]
        def setUp(self) -> None:
            pass

        def delayDisplay(self, message: str, msec: int = 100) -> None:  # noqa: ARG002
            pass

    class VTKObservationMixin:  # type: ignore[no-redef]
        def __init__(self) -> None:
            pass

        def addObserver(self, *args: Any, **kwargs: Any) -> None:
            pass

        def removeObservers(self, *args: Any, **kwargs: Any) -> None:
            pass


from ImplantVNLib.logic.demo_case import DEMO_CASE_KEYS, DemoCaseBundle, get_demo_bundle
from ImplantVNLib.logic.demo_scene import load_demo_scene
from ImplantVNLib.logic.env_check import EnvCheckResult, run_env_check
from ImplantVNLib.logic.mrml_bridge import sync_layer_display_nodes
from ImplantVNLib.logic.pano_step import (
    PanoStepPresenter,
    PanoStepState,
    PanoStepWidget,
    extract_markups_control_points_lps,
)
from ImplantVNLib.logic.reslice import ReslicePlanes, apply_reslice_to_slicer_nodes
from ImplantVNLib.logic.shell_logic import ShellSession
from ImplantVNLib.ui.main_shell import ImplantVNShellView

REGISTERED_STEPS: Dict[int, Dict[str, Any]] = {
    2: {
        "f_code": "F02",
        "artifact_id": "fdi_site",
        "presenter_cls": PanoStepPresenter,
        "widget_cls": PanoStepWidget,
    },
}


class ImplantVN(ScriptedLoadableModule):
    """Module registration metadata for 3D Slicer >= 5.8."""

    def __init__(self, parent: Any) -> None:
        ScriptedLoadableModule.__init__(self, parent)
        if self.parent is not None:
            self.parent.title = _("DIBIX Implant")
            self.parent.categories = [translate("qSlicerAbstractCoreModule", "Dental")]
            self.parent.dependencies = []
            self.parent.contributors = ["ImplantVN Team"]
            self.parent.helpText = _(
                "AI Implant Treatment Decision Support System — vỏ tích hợp 9 bước "
                "cho kế hoạch implant một răng (nguyên mẫu nghiên cứu nội bộ)."
            )
            self.parent.acknowledgementText = _(
                "Internal research prototype — NOT for clinical treatment decisions."
            )


class ImplantVNWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    """Qt presentation layer for ImplantVN; delegates everything to ``ImplantVNLogic``."""

    def __init__(self, parent: Any = None) -> None:
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self.logic: Optional[ImplantVNLogic] = None
        self.shell_view: Optional[ImplantVNShellView] = None
        self.pano_step_widget: Optional[PanoStepWidget] = None
        self._parameter_node: Any = None
        self._chrome_saved: Any = None

    def setup(self) -> None:
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = ImplantVNLogic()
        self.shell_view = ImplantVNShellView(
            self.logic.session, parent=self.parent, demo_loader=self.logic.loadDemoCase,
            scene_loader=self.logic.stageBundleScene, scene_sync=self.logic.syncSceneLayers,
        )
        self.pano_step_widget = PanoStepWidget(
            self.logic.pano_step,
            parent=self.parent,
            reviewer_provider=self.shell_view._actor_id,
        )
        if (
            self.shell_view._step_stack is not None
            and self.pano_step_widget.widget is not None
        ):
            step2_page = self.shell_view._step_stack.widget(1)
            if step2_page is not None and step2_page.layout() is not None:
                step2_page.layout().insertWidget(2, self.pano_step_widget.widget)
        if self.layout is not None and self.shell_view.root_widget is not None:
            self.layout.addWidget(self.shell_view.root_widget)

        if _HAS_SLICER and slicer is not None:
            self.addObserver(slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self.onSceneStartClose)
            self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndCloseEvent, self.onSceneEndClose)
            self.initializeParameterNode()

    def cleanup(self) -> None:
        self.restoreChrome()
        self.removeObservers()
        if getattr(self, "shell_view", None) is not None:
            self.shell_view.dispose_panels()

    def enter(self) -> None:
        if _HAS_SLICER:
            self.initializeParameterNode()
            self.applyCompactChrome()
            self.applyPanelWidth()
            self._scheduleAutoLoad()

    # Thanh/logo Slicer ít dùng ẩn tạm khi ở module ImplantVN (chế độ Trải nghiệm) để 3D + MPR >= 70% diện tích cửa sổ.
    _HIDE_TOOLBARS = ("CaptureToolBar", "ViewersToolBar", "MouseModeToolBar", "UndoRedoToolBar", "DialogToolBar")

    def applyCompactChrome(self) -> None:
        if getattr(self, "_chrome_saved", None) is not None or self.logic is None or not self.logic.session.demo_mode:
            return
        try:
            win = slicer.util.mainWindow()
            if win is None:
                return
            saved: Dict[str, Any] = {"toolbars": []}
            bar = win.statusBar()
            saved["status"] = bool(bar.isVisible())
            bar.hide()
            slicer.util.setApplicationLogoVisible(False)
            slicer.util.setModulePanelTitleVisible(False)
            for name in self._HIDE_TOOLBARS:
                for tb in win.findChildren("QToolBar", name):
                    if tb.isVisible():
                        saved["toolbars"].append(tb)
                        tb.hide()
            self._chrome_saved = saved
            for i in range(self.layout.count()):
                w = self.layout.itemAt(i).widget()
                if w is not None and str(getattr(w, "text", "")).startswith("Help"):
                    w.hide()  # Help & Acknowledgement của module (chỉ trong panel này)
                    self._help_widget = w
                    break
        except Exception:  # noqa: BLE001 - chỉ tối ưu bố cục
            pass

    def restoreChrome(self) -> None:
        saved = getattr(self, "_chrome_saved", None)
        if saved is None:
            return
        self._chrome_saved = None
        try:
            win = slicer.util.mainWindow()
            if saved.get("status") and win is not None:
                win.statusBar().show()
            slicer.util.setApplicationLogoVisible(True)
            slicer.util.setModulePanelTitleVisible(True)
            if getattr(self, "_help_widget", None) is not None:
                self._help_widget.show()
            for tb in saved["toolbars"]:
                tb.show()
        except Exception:  # noqa: BLE001
            pass

    def applyPanelWidth(self) -> None:
        """Thu hẹp panel trái về ~28% cửa sổ (tối đa 30%) để 3D + MPR chiếm >= 70%."""
        try:
            import qt  # type: ignore
            from ImplantVNLib.ui.main_shell import PANEL_MAX_FRACTION, panel_width_for

            win = slicer.util.mainWindow()
            dock = win.findChild("QDockWidget", "PanelDockWidget") if win is not None else None
            if dock is None:
                return
            probe = win.findChild("ctkCollapsibleButton", "DataProbeCollapsibleWidget")
            if probe is not None:
                probe.collapsed = True  # nhường chiều cao cho panel ImplantVN
            width = panel_width_for(win.width)
            dock.setMaximumWidth(int(PANEL_MAX_FRACTION * win.width) + 24)
            win.resizeDocks([dock], [width], qt.Qt.Horizontal)
        except Exception:  # noqa: BLE001 - chỉ là tối ưu bố cục, không được làm hỏng việc mở module
            pass

    def _scheduleAutoLoad(self) -> None:
        """Mở module lần đầu: tự nạp ca thật hàm dưới (nếu có), trừ khi IMPLANTVN_NO_AUTOLOAD=1."""
        if getattr(self, "_autoloaded", False) or os.environ.get("IMPLANTVN_NO_AUTOLOAD", "") == "1":
            return
        self._autoloaded = True
        import qt  # type: ignore

        qt.QTimer.singleShot(300, self.autoLoadDefaultCase)

    def autoLoadDefaultCase(self) -> None:
        from ImplantVNLib.logic.real_sample import real_samples_available
        from ImplantVNLib.ui.main_shell import DEFAULT_CASE_KEY

        view = self.shell_view
        if view is None or view.session.demo_bundle is not None or not real_samples_available():
            return
        view.open_case(DEFAULT_CASE_KEY)

    def exit(self) -> None:
        self._parameter_node = None
        self.restoreChrome()

    def onSceneStartClose(self, _caller: Any = None, _event: Any = None) -> None:
        self._parameter_node = None
        if self.shell_view is not None and self.shell_view.chairside is not None:
            self.shell_view.scene_closing()

    def onSceneEndClose(self, _caller: Any = None, _event: Any = None) -> None:
        if self.shell_view is not None and self.shell_view.chairside is not None:
            self.shell_view.scene_closed()
        if self.parent is not None and getattr(self.parent, "isEntered", False):
            self.initializeParameterNode()

    def initializeParameterNode(self) -> None:
        if self.logic is not None:
            self._parameter_node = self.logic.getParameterNode()


class ImplantVNLogic(ScriptedLoadableModuleLogic):
    """Slicer Logic orchestrating ``ShellSession`` and MRML synchronization."""

    def __init__(self, parent: Any = None, *, pathway: str = "mandible", workflow_mode: str = "demo") -> None:
        ScriptedLoadableModuleLogic.__init__(self, parent)
        # A11-15: giao diện Slicer mặc định "Trải nghiệm/Demo"; ShellSession tự nó mặc định "audit" (test, kiểm định).
        self.session = ShellSession(pathway=pathway, workflow_mode=workflow_mode)
        self.pano_step = PanoStepPresenter()
        self.step_presenters: Dict[int, Any] = {2: self.pano_step}

    def getStepPresenter(self, step_idx: int) -> Any:
        return self.step_presenters.get(step_idx)

    def extractArchControlPoints(self, markups_node: Any) -> Any:
        return extract_markups_control_points_lps(markups_node)

    def runPanoFdiStep(
        self,
        control_points: Any,
        volume: Any,
        teeth_mask: Any,
        *,
        config: Any,
        fdi_config: Any = None,
        input_frame: str = "CBCT_LPS",
        arch_jaw: str = "combined",
        teeth_affine: Any = None,
        pano_source: str = "cbct_reconstruction",
        render_cpr: bool = True,
    ) -> PanoStepState:
        return self.pano_step.run(
            control_points,
            volume,
            teeth_mask,
            config=config,
            fdi_config=fdi_config,
            input_frame=input_frame,
            arch_jaw=arch_jaw,
            teeth_affine=teeth_affine,
            pano_source=pano_source,
            render_cpr=render_cpr,
        )

    def selectMissingSiteFdi(
        self,
        fdi: Any,
        *,
        reviewer: str,
        reviewers_path: Optional[Union[Path, str]] = None,
    ) -> PanoStepState:
        return self.pano_step.select_missing_site(
            fdi,
            reviewer=reviewer,
            reviewers_path=reviewers_path,
        )

    def checkEnvironment(self) -> EnvCheckResult:
        return self.session.check_environment(check_slicer=_HAS_SLICER)

    def alignImplantViews(
        self,
        platform_lps: Any,
        axis_lps: Any,
        bl_dir_lps: Any = None,
        *,
        depth_mm: float = 0.0,
        slice_nodes: Optional[Dict[str, Any]] = None,
    ) -> ReslicePlanes:
        planes = self.session.align_reslice_to_implant(
            platform_lps=platform_lps,
            axis_lps=axis_lps,
            bl_dir_lps=bl_dir_lps,
            depth_mm=depth_mm,
        )
        if _HAS_SLICER and slice_nodes:
            apply_reslice_to_slicer_nodes(planes, slice_nodes)
        return planes

    def loadDemoCase(self, case_key: str) -> DemoCaseBundle:
        """Chạy pipeline demo phantom R46/R16, dựng cảnh MRML và gắn vào phiên (chưa duyệt bước nào)."""
        from ImplantVNLib.logic.real_sample import is_real_key

        if is_real_key(case_key):
            return self.loadRealSampleCase(case_key)
        if case_key not in DEMO_CASE_KEYS:
            raise ValueError(f"Mã ca demo không hợp lệ: {case_key!r}")
        bundle = get_demo_bundle(case_key)
        old_scene = self.session.demo_scene
        scene = None
        if _HAS_SLICER:
            if old_scene is not None:
                old_scene.remove_all()
            scene = load_demo_scene(bundle)
        self.session.load_demo_bundle(bundle, scene)
        if scene is not None:
            self.syncLayerNodes(scene.layer_node_map())
        self.session.sync_demo_scene()
        self.fitViews(scene)
        return bundle

    def loadRealSampleCase(self, case_key: str) -> Any:
        """Nạp ca mẫu THẬT đã ẩn danh (chỉ nội bộ): CBCT + lưới; bước thiếu dữ liệu bị khóa kèm lý do."""
        from ImplantVNLib.logic.real_sample import get_real_bundle
        from ImplantVNLib.logic.real_sample_scene import load_real_sample_scene

        bundle = get_real_bundle(case_key)
        old_scene = self.session.demo_scene
        scene = None
        if _HAS_SLICER:
            if old_scene is not None:
                old_scene.remove_all()
            scene = load_real_sample_scene(bundle)
        self.session.load_real_bundle(bundle, scene)
        if scene is not None:
            self.syncLayerNodes(scene.layer_node_map())
        self.session.sync_demo_scene()
        self.fitViews(scene)
        return bundle

    def fitViews(self, scene: Any) -> Any:
        """Sau khi nạp ca: layout 4 khung, ResetFieldOfView Red/Yellow/Green, camera 3D vào giữa vòng răng."""
        if not _HAS_SLICER or scene is None:
            return None
        from ImplantVNLib.logic.view_fit import fit_views

        arch = list(getattr(scene, "mesh_nodes", []) or [])
        if not arch:
            arch = [n for k, ns in (getattr(scene, "groups", {}) or {}).items() if k != "volume" for n in ns]
        return fit_views(getattr(scene, "volume_node", None), arch)

    def stageBundleScene(self, bundle: Any) -> Any:
        """A11-09: dựng cảnh MRML cho bundle đã xác minh (mở phiên); gỡ cảnh cũ. Không có Slicer -> None."""
        if not _HAS_SLICER:
            return None
        old_scene = self.session.demo_scene
        if old_scene is not None:
            old_scene.remove_all()
        if getattr(bundle, "is_real", False):
            from ImplantVNLib.logic.real_sample_scene import load_real_sample_scene

            return load_real_sample_scene(bundle)
        return load_demo_scene(bundle)

    def syncSceneLayers(self, scene: Any) -> None:
        self.syncLayerNodes(scene.layer_node_map())
        self.session.sync_demo_scene()

    def syncLayerNodes(self, node_map: Dict[str, Any]) -> None:
        effective = self.session.effective_layers()
        sync_layer_display_nodes(effective, node_map)


class ImplantVNTest(ScriptedLoadableModuleTest):
    """Self-test runnable inside Slicer's Reload & Test harness."""

    def setUp(self) -> None:
        if _HAS_SLICER and slicer is not None:
            slicer.mrmlScene.Clear(0)

    def runTest(self) -> None:
        self.setUp()
        self.test_ImplantVN_shell_smoke()

    def test_ImplantVN_shell_smoke(self) -> None:
        self.delayDisplay("Kiểm tra shell ImplantVN...")
        logic = ImplantVNLogic(pathway="mandible")
        env = logic.checkEnvironment()
        if not env.ok:
            raise AssertionError(f"Env check failed: {env.errors}")
        planes = logic.alignImplantViews(
            platform_lps=(10.0, 20.0, 30.0),
            axis_lps=(0.0, 0.0, -1.0),
            bl_dir_lps=(0.0, 1.0, 0.0),
            depth_mm=5.0,
        )
        if planes.Slice_BL.shape != (4, 4):
            raise AssertionError("Slice_BL phải là ma trận 4x4")
        self.delayDisplay("ImplantVN shell smoke test đạt!")
