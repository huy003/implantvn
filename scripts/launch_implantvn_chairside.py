"""Slicer --no-main-window entry point for the DIBIX Studio Chairside shell."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _load_default_brand():
    try:
        from ImplantVNLib.branding import get_brand

        return get_brand()
    except ImportError:
        ext = Path(globals().get("__file__", sys.argv[0])).resolve().parents[1] / "slicer" / "ImplantVN"
        ext_str = str(ext)
        sys.path.insert(0, ext_str)
        try:
            from ImplantVNLib.branding import get_brand

            return get_brand()
        finally:
            if ext_str in sys.path:
                sys.path.remove(ext_str)


BRAND = _load_default_brand()
TITLE = BRAND.window_title


class ChairsideWindow:
    """Keep the module's existing session, MRML observers and panel lifetime together."""

    def __init__(self, slicer, qt, smoke):
        from ImplantVNLib.branding import get_brand
        from ImplantVNLib.ui.main_shell import panel_width_for
        from ImplantVNLib.ui.studio_chrome import StudioChrome

        self.slicer = slicer
        self.brand = get_brand()
        self.window = qt.QWidget()
        self.window.setObjectName("DibixStudioWindow")
        self.window.setWindowTitle(self.brand.window_title)
        if smoke:
            self.window.setAttribute(qt.Qt.WA_DontShowOnScreen)
        outer = qt.QVBoxLayout(self.window)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        split = qt.QSplitter(qt.Qt.Horizontal)
        split.setChildrenCollapsible(False)

        right_pane = qt.QWidget()
        right_layout = qt.QVBoxLayout(right_pane)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        viewport = qt.QWidget()
        self.manager = slicer.qSlicerLayoutManager(viewport)
        self.manager.setMRMLScene(slicer.mrmlScene)
        slicer.app.setLayoutManager(self.manager)
        self.manager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)

        # ImplantVNWidget.setup owns ImplantVNShellView, including its scene close handlers.
        self.widget = slicer.util.getModuleWidget("ImplantVN")
        self.widget.enter()
        self.shell = self.widget.shell_view
        panel = self.shell.root_widget
        panel.setMinimumWidth(280)

        self.chrome = StudioChrome(
            self.window,
            self.shell,
            self.manager,
            slicer,
            brand=self.brand,
            qt_module=qt,
        )
        outer.addWidget(self.chrome.topbar.widget)
        outer.addWidget(split, 1)
        outer.addWidget(self.chrome.footer.widget)

        right_layout.addWidget(self.chrome.welcome.widget)
        right_layout.addWidget(self.chrome.ortho_card.widget)
        if getattr(self.chrome, "qc_drawer", None) is not None:
            right_layout.addWidget(self.chrome.qc_drawer.widget)
        right_layout.addWidget(viewport, 1)

        split.addWidget(panel)
        split.addWidget(right_pane)
        split.setStretchFactor(1, 1)
        self.window.resize(1280, 800)
        left = panel_width_for(1280)
        split.setSizes([left, 1280 - left])
        self.chrome.sync()

    def start(self, args):
        shell = self.shell
        chrome = getattr(self, "chrome", None)
        shell.chairside.advanced.setChecked(False)
        shell.set_workflow_mode(args.mode)
        if chrome is not None:
            chrome.sync()
        if args.headless_smoke:
            self.window.show()
        else:
            self.window.showMaximized()
        self.slicer.app.processEvents()
        if args.case:
            shell.open_case(args.case)
            self.slicer.app.processEvents()
            session = shell.session
            if (getattr(session.demo_bundle, "case_key", None) != args.case
                    or session.demo_scene is None or not session.demo_scene.mesh_nodes
                    or session.demo_scene.volume_node.GetImageData() is None):
                raise RuntimeError("Demo load failed")
        if chrome is not None:
            chrome.sync()
        if (shell.session.workflow_mode != args.mode or shell.chairside.advanced.checked
                or len(shell.chairside.pages) != 4 or not shell.root_widget.visible
                or self.manager.threeDWidget(0) is None
                or any(self.manager.sliceWidget(name) is None for name in ("Red", "Yellow", "Green"))):
            raise RuntimeError("Chairside initialization failed")

    def shutdown(self, status=0):
        try:
            chrome = getattr(self, "chrome", None)
            if chrome is not None:
                chrome.dispose()
            self.slicer.mrmlScene.Clear(0)
            self.slicer.app.processEvents()
            if self.shell.session.demo_bundle is not None or self.shell.session.demo_scene is not None:
                status = 1
            self.widget.layout.addWidget(self.shell.root_widget)
            self.widget.exit()
            self.widget.cleanup()
            self.window.hide()
        except Exception:
            status = 1
        if status:
            print("Chairside startup or scene close failed. Check clinic_preflight.py.", file=sys.stderr)
        else:
            print("Chairside scene closed OK", flush=True)
        self.slicer.util.exit(status)


def main(slicer, argv=None):
    global _chairside
    window = None
    try:
        import qt

        root = Path(globals().get("__file__", sys.argv[0])).resolve().parents[1]
        extension = root / "slicer" / "ImplantVN"
        if Path(slicer.modules.implantvn.path).resolve().parent != extension:
            raise RuntimeError("Unexpected ImplantVN module")
        sys.path[:0] = [str(root), str(extension)]
        import ivn
        from ImplantVNLib.logic.launcher import BUNDLE_ENV, bundle_root, parse_args

        if Path(ivn.__file__).resolve().parents[1] != root:
            raise RuntimeError("Unexpected ivn installation")
        args = parse_args(argv)
        os.environ["IMPLANTVN_NO_AUTOLOAD"] = "1"
        folder = bundle_root(root, os.environ, args.bundle_dir)
        if folder:
            os.environ[BUNDLE_ENV] = str(folder)
        if args.bundle_dir and not folder:
            raise ValueError("Invalid bundle directory")
        if args.case and (not folder or not (folder / args.case / "manifest.json").is_file()):
            raise ValueError("Missing local demo bundle")
        window = ChairsideWindow(slicer, qt, args.headless_smoke)
        _chairside = window  # Slicer returns to its event loop after this script.
        window.start(args)
        if args.headless_smoke:
            print("Chairside startup OK", args.case or "empty", args.mode, flush=True)
            window.shutdown()
        else:
            slicer.app.connect("lastWindowClosed()", window.shutdown)
    except SystemExit as exc:
        slicer.util.exit(exc.code)
    except Exception:
        print("Chairside initialization failed. Check Slicer and demo bundles.", file=sys.stderr)
        if window:
            window.shutdown(1)
        else:
            slicer.util.exit(1)


if __name__ == "__main__":
    if hasattr(sys.modules.get("slicer"), "mrmlScene"):
        main(sys.modules["slicer"])
    else:
        # Optional host-Python CLI, also works in a clean standard-library installation.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic"))
        from launcher import main as launch

        raise SystemExit(launch())
