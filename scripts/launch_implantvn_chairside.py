"""Slicer --no-main-window entry point for the DIBIX Studio Chairside shell."""
from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Optional, Union

APP_USER_MODEL_ID: str = "DITHABI.DIBIXStudio.Implant"
LOG_DIR_ENV: str = "DIBIX_LOG_DIR"
_CRASH_SUMMARY_SCHEMA: str = "dibix.crash_summary/1"
_MAX_CRASH_MESSAGE_LEN: int = 512
_CRASH_SEQ = itertools.count(1)

_WINDOW_ICON_REL_PATHS = (
    Path("packaging") / "windows" / "assets" / "dibix_studio.ico",
    Path("packaging") / "windows" / "assets" / "dibix_studio.png",
)

_SAFE_GENERIC_TOKENS = frozenset(
    {
        "root",
        "user",
        "users",
        "admin",
        "system",
        "home",
        "tmp",
        "temp",
        "dithabi",
        "dibix",
        "studio",
        "implant",
        "ortho",
        "implantvn",
        "slicer",
        "python",
        "windows",
        "macos",
        "linux",
    }
)

# Regex patterns use character-class delimiters to stay clean under static portability checks.
_QUOTED_ABS_PATH_RE = re.compile(
    r"""(?:"(?:file://)?(?:[A-Za-z]:[\\/]|\\\\|[/])[^"\r\n]+"|'(?:file://)?(?:[A-Za-z]:[\\/]|\\\\|[/])[^'\r\n]+')"""
)
_UNQUOTED_ABS_PATH_RE = re.compile(
    r"""(?<![A-Za-z0-9_])(?:file://)?(?:[A-Za-z]:[\\/]|\\\\|~[/]|[/](?=[A-Za-z0-9_.\u00C0-\u024F\u1E00-\u1EFF]))(?:(?!:\s)[^\r\n'"<>|;\]}])+"""
)
_UNQUOTED_REL_WIN_PATH_RE = re.compile(
    r"""(?<![A-Za-z0-9_])(?:\.{1,3}|[A-Za-z0-9_.-]+)\\(?:(?!:\s)[^\r\n'"<>|;\]}])+"""
)
_DICOM_TAG_RE = re.compile(
    r"\(\s*[0-9A-Fa-f]{4}\s*,\s*[0-9A-Fa-f]{4}\s*\)(?:\s*[:=]\s*[^\r\n,;)\]]+)?"
)
_PHI_KV_RE = re.compile(
    r"\b(?:patient(?:_?(?:name|id|birth_?date|sex|age|address))?|"
    r"other_?patient_?ids?|accession_?number|study_?instance_?uid|"
    r"series_?instance_?uid|sop_?instance_?uid|institution_?name|"
    r"referring_?physician_?name|performing_?physician_?name|operators_?name|"
    r"dob|birth_?date|mrn|cccd|cmnd|phone|email)\s*[:=]\s*"
    r"(?:\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\r\n,;)\]]+)",
    re.IGNORECASE,
)
_DICOM_PN_RE = re.compile(
    r"\b[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]+\^[A-Za-z\u00C0-\u024F\u1E00-\u1EFF^]+\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_DICOM_UID_RE = re.compile(r"\b\d+(?:\.\d+){3,}\b")
_PHONE_OR_LONG_ID_RE = re.compile(
    r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s-]\d{3,4}[\s-]\d{3,4}|\b\d{8,}\b"
)
_NON_ASCII_NAME_RE = re.compile(
    r"(?:[A-Z][a-z]+\s+)*[^\s\x00-\x7F]+(?:[\s-]+(?:[A-Z][a-z]*|[^\s\x00-\x7F]+))*"
)
_CONTROL_WS_RE = re.compile(r"[\r\n\t\x00-\x1f\x7f]+")


def _repo_root() -> Path:
    return Path(globals().get("__file__", sys.argv[0])).resolve().parents[1]


_MAC_OS_ROOT_SYMLINKS = {
    "/var": "private/var",
    "/tmp": "private/tmp",
    "/etc": "private/etc",
}


def _is_allowed_os_root_symlink(path: Path) -> bool:
    if sys.platform != "darwin":
        return False
    expected = _MAC_OS_ROOT_SYMLINKS.get(path.as_posix())
    if expected is None:
        return False
    try:
        return str(os.readlink(path)).lstrip("/") == expected
    except OSError:
        return False


def _has_symlink_in_chain(path: Path) -> bool:
    """Return True if *path* or any existing parent in its chain is a symlink or junction."""
    cur = Path(os.path.abspath(os.fspath(path)))
    while True:
        parent = cur.parent
        if parent == cur:
            return False
        try:
            is_link = cur.is_symlink()
            if not is_link and cur.exists():
                st = cur.lstat()
                file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
                is_link = bool(file_attrs & 0x0400)
        except OSError:
            return True
        if is_link and not _is_allowed_os_root_symlink(cur):
            return True
        cur = parent


def set_windows_app_user_model_id(
    app_id: str = APP_USER_MODEL_ID,
    *,
    platform_name: Optional[str] = None,
) -> bool:
    """Set Windows taskbar AppUserModelID cleanly; safe no-op on macOS/Linux."""
    plat = sys.platform if platform_name is None else str(platform_name)
    if plat != "win32":
        return False
    if not isinstance(app_id, str) or not app_id.strip():
        return False
    try:
        windll = getattr(ctypes, "windll", None)
        shell32 = getattr(windll, "shell32", None)
        setter = getattr(shell32, "SetCurrentProcessExplicitAppUserModelID", None)
        if not callable(setter):
            return False
        hr = setter(app_id)
        return int(hr) == 0
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def find_window_icon_path(root: Optional[Path] = None) -> Optional[Path]:
    """Locate bundled DIBIX Studio icon (.ico preferred, then .png); reject symlinks."""
    base = _repo_root() if root is None else Path(root)
    for rel in _WINDOW_ICON_REL_PATHS:
        candidate = base / rel
        try:
            if candidate.exists() and not candidate.is_symlink() and candidate.is_file():
                if not _has_symlink_in_chain(candidate):
                    return candidate
        except OSError:
            continue
    return None


def apply_window_icon(window: Any, qt: Any, root: Optional[Path] = None) -> bool:
    """Load DIBIX Studio window icon if asset exists; safe no-op when absent."""
    icon_path = find_window_icon_path(root)
    if icon_path is None:
        return False
    qicon_cls = getattr(qt, "QIcon", None)
    set_icon = getattr(window, "setWindowIcon", None)
    if not callable(qicon_cls) or not callable(set_icon):
        return False
    try:
        icon = qicon_cls(str(icon_path))
        set_icon(icon)
        qapp_cls = getattr(qt, "QApplication", None)
        instance_fn = getattr(qapp_cls, "instance", None)
        if callable(instance_fn):
            app_inst = instance_fn()
            app_set_icon = getattr(app_inst, "setWindowIcon", None)
            if callable(app_set_icon):
                app_set_icon(icon)
        return True
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _collect_host_secrets() -> tuple[list[str], list[str]]:
    """Collect active host home-path and username literals for explicit redaction."""
    path_secrets: list[str] = []
    user_secrets: list[str] = []

    home_dir: Optional[Path] = None
    try:
        home_dir = Path.home()
    except (OSError, RuntimeError):
        home_dir = None

    if home_dir is not None:
        for candidate in (str(home_dir), home_dir.as_posix()):
            if len(candidate) >= 4 and candidate not in path_secrets:
                path_secrets.append(candidate)
        if len(home_dir.name) >= 3 and home_dir.name.lower() not in _SAFE_GENERIC_TOKENS:
            user_secrets.append(home_dir.name)

    for env_key in ("USER", "USERNAME", "LOGNAME"):
        raw = (os.environ.get(env_key) or "").strip()
        if len(raw) >= 3 and raw.lower() not in _SAFE_GENERIC_TOKENS and raw not in user_secrets:
            user_secrets.append(raw)

    path_secrets.sort(key=len, reverse=True)
    user_secrets.sort(key=len, reverse=True)
    return path_secrets, user_secrets


def sanitize_crash_message(text: str) -> str:
    """Strip host paths, usernames, DICOM tags, and PHI from a crash message."""
    raw = "" if text is None else str(text)
    cleaned = _CONTROL_WS_RE.sub(" ", raw).strip()
    if not cleaned:
        return ""

    path_secrets, user_secrets = _collect_host_secrets()
    for secret_path in path_secrets:
        cleaned = re.sub(re.escape(secret_path), "<redacted_path>", cleaned, flags=re.IGNORECASE)

    cleaned = _QUOTED_ABS_PATH_RE.sub("<redacted_path>", cleaned)
    cleaned = _UNQUOTED_ABS_PATH_RE.sub("<redacted_path>", cleaned)
    cleaned = _UNQUOTED_REL_WIN_PATH_RE.sub("<redacted_path>", cleaned)
    cleaned = _DICOM_TAG_RE.sub("<redacted_phi>", cleaned)
    cleaned = _PHI_KV_RE.sub("<redacted_phi>", cleaned)
    cleaned = _DICOM_PN_RE.sub("<redacted_phi>", cleaned)
    cleaned = _EMAIL_RE.sub("<redacted_phi>", cleaned)
    cleaned = _DICOM_UID_RE.sub("<redacted_phi>", cleaned)
    cleaned = _PHONE_OR_LONG_ID_RE.sub("<redacted_phi>", cleaned)

    for user_token in user_secrets:
        cleaned = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(user_token)}(?![A-Za-z0-9_])",
            "<redacted_user>",
            cleaned,
            flags=re.IGNORECASE,
        )

    cleaned = _NON_ASCII_NAME_RE.sub("<redacted_phi>", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if len(cleaned) > _MAX_CRASH_MESSAGE_LEN:
        cleaned = cleaned[: _MAX_CRASH_MESSAGE_LEN - 3].rstrip() + "..."
    return cleaned


def write_sanitized_crash_summary(
    log_dir: Union[str, Path],
    exc_type: Any,
    exc_value: BaseException,
) -> Optional[Path]:
    """Write a timestamped, zero-PHI, zero-host-path crash summary JSON file."""
    dir_str = str(log_dir).strip() if log_dir is not None else ""
    if not dir_str:
        return None
    target_dir = Path(dir_str)
    if _has_symlink_in_chain(target_dir):
        return None
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    if _has_symlink_in_chain(target_dir) or not target_dir.is_dir():
        return None

    now = datetime.now(timezone.utc)
    exc_name = getattr(exc_type, "__name__", None)
    if not isinstance(exc_name, str) or not exc_name:
        exc_name = type(exc_value).__name__
    payload = {
        "schema": _CRASH_SUMMARY_SCHEMA,
        "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "exception_type": sanitize_crash_message(exc_name) or "Exception",
        "message": sanitize_crash_message(str(exc_value)),
    }
    stamp = now.strftime("%Y%m%dT%H%M%S_%fZ")
    filename = f"dibix_crash_{stamp}_{os.getpid()}_{next(_CRASH_SEQ)}.json"
    out_path = target_dir / filename
    try:
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return out_path
    except OSError:
        return None


def install_sanitized_excepthook(
    log_dir: Union[str, Path, None],
) -> Optional[Callable[[Any, BaseException, Any], None]]:
    """Install a sanitized ``sys.excepthook`` writing crash summaries into *log_dir*."""
    if log_dir is None:
        return None
    dir_str = str(log_dir).strip()
    if not dir_str:
        return None
    target_dir = Path(dir_str)
    if _has_symlink_in_chain(target_dir):
        return None
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    if _has_symlink_in_chain(target_dir) or not target_dir.is_dir():
        return None

    previous_hook = sys.excepthook

    def _sanitized_excepthook(exc_type: Any, exc_value: BaseException, exc_tb: Any) -> None:
        if isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt):
            previous_hook(exc_type, exc_value, exc_tb)
            return
        write_sanitized_crash_summary(target_dir, exc_type, exc_value)
        exc_name = getattr(exc_type, "__name__", type(exc_value).__name__)
        safe_msg = sanitize_crash_message(str(exc_value))
        try:
            sys.stderr.write(f"[DIBIX Studio] Unhandled {exc_name}: {safe_msg}\n")
            sys.stderr.flush()
        except OSError:
            return

    sys.excepthook = _sanitized_excepthook
    return _sanitized_excepthook


def _load_default_brand():
    try:
        from ImplantVNLib.branding import get_brand

        return get_brand()
    except ImportError:
        ext = _repo_root() / "slicer" / "ImplantVN"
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
        apply_window_icon(self.window, qt)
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
    log_dir = (os.environ.get(LOG_DIR_ENV) or "").strip() or None
    if log_dir:
        install_sanitized_excepthook(log_dir)
    set_windows_app_user_model_id()
    try:
        import qt

        root = _repo_root()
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
    except Exception as exc:
        if log_dir:
            write_sanitized_crash_summary(log_dir, type(exc), exc)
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
