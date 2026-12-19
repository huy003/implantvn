"""Slicer --no-main-window entry point for the DIBIX Studio Chairside shell."""
from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import importlib.util
import itertools
import json
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Callable, Optional, Union

APP_USER_MODEL_ID: str = "DITHABI.DIBIXStudio.Implant"
LOG_DIR_ENV: str = "DIBIX_LOG_DIR"
_CRASH_SUMMARY_SCHEMA: str = "dibix.crash_summary/1"
_MAX_CRASH_FRAMES: int = 64
_MAX_CRASH_FILES_KEPT: int = 10
_MAX_CRASH_FILES_PER_PROCESS: int = 50
_MAX_IDENT_LEN: int = 64
_CRASH_SEQ = itertools.count(1)
_CRASH_LOCK = threading.Lock()
_CRASH_FILES_WRITTEN: int = 0
_HOOK_STATE = threading.local()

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
        "localhost",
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

_STRICT_EXC_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_UNSAFE_MOD_CHAR_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_UNSAFE_FUNC_CHAR_RE = re.compile(r"[^A-Za-z0-9_<>.-]+")


def _repo_root() -> Path:
    return Path(globals().get("__file__", sys.argv[0])).resolve().parents[1]


def _load_app_paths_module() -> Any:
    """Load stdlib-only ``app_paths.py`` without importing ``ImplantVNLib.logic.__init__``."""
    loaded = sys.modules.get("ImplantVNLib.logic.app_paths")
    if loaded is not None:
        return loaded
    cached = sys.modules.get("_dibix_app_paths")
    if cached is not None:
        return cached
    target = _repo_root() / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "app_paths.py"
    if not target.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_dibix_app_paths", os.fspath(target))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_dibix_app_paths"] = mod
    try:
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        sys.modules.pop("_dibix_app_paths", None)
        raise


def _bootstrap_app_paths(*, create_dirs: bool = False) -> Any:
    """Apply ``DIBIX_DATA_ROOT`` env derivation once (no-op when unset)."""
    mod = _load_app_paths_module()
    if mod is None:
        return None
    apply_fn = getattr(mod, "apply_data_root_env", None)
    if not callable(apply_fn):
        return None
    return apply_fn(create_dirs=create_dirs)


_bootstrap_app_paths()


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
    except (OSError, ValueError):
        return False


def _has_symlink_in_chain(path: Path) -> bool:
    """Return True if *path* or any existing parent in its chain is a symlink or junction."""
    try:
        cur = Path(os.path.abspath(os.fspath(path)))
    except (OSError, TypeError, ValueError):
        return True
    while True:
        parent = cur.parent
        if parent == cur:
            return False
        try:
            is_link = cur.is_symlink()
            if not is_link and os.path.lexists(os.fspath(cur)):
                st = cur.lstat()
                file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
                is_link = bool(file_attrs & 0x0400)
        except (OSError, ValueError):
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
        except (OSError, ValueError):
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


def _collect_user_tokens() -> list[str]:
    tokens: list[str] = []
    try:
        home_name = Path.home().name.strip()
        if len(home_name) >= 3 and home_name.lower() not in _SAFE_GENERIC_TOKENS:
            tokens.append(home_name.lower())
    except (OSError, RuntimeError):
        home_name = ""
    for env_key in ("USER", "USERNAME", "LOGNAME", "COMPUTERNAME"):
        raw = (os.environ.get(env_key) or "").strip()
        if len(raw) >= 3 and raw.lower() not in _SAFE_GENERIC_TOKENS and raw.lower() not in tokens:
            tokens.append(raw.lower())
    return tokens


def _contains_host_token(text: str, user_tokens: list[str]) -> bool:
    low = text.lower()
    return any(tok in low for tok in user_tokens)


def _safe_exc_name(exc_type: Any, exc_value: Any) -> str:
    """Return a strict identifier-only exception class name (never leaks paths or PHI)."""
    name: Any = None
    try:
        name = getattr(exc_type, "__name__", None)
    except Exception:
        name = None
    if not isinstance(name, str) or not name:
        try:
            name = type(exc_value).__name__
        except Exception:
            return "Exception"
    if not isinstance(name, str):
        return "Exception"
    name = name.strip()
    if (
        not name
        or len(name) > _MAX_IDENT_LEN
        or not _STRICT_EXC_NAME_RE.match(name)
        or _contains_host_token(name, _collect_user_tokens())
    ):
        return "Exception"
    return name


def _extract_safe_frames(exc_tb: Any) -> list[str]:
    """Extract ``module:function:lineno`` strings only — zero paths, zero locals, zero source lines."""
    frames: list[str] = []
    user_tokens = _collect_user_tokens()
    tb = exc_tb
    while tb is not None and len(frames) < _MAX_CRASH_FRAMES:
        try:
            frame = tb.tb_frame
            raw_mod = frame.f_globals.get("__name__") if isinstance(frame.f_globals, dict) else None
            if not isinstance(raw_mod, str) or not raw_mod.strip():
                co_file = frame.f_code.co_filename
                raw_mod = Path(co_file).stem if isinstance(co_file, str) and co_file else ""
            raw_func = frame.f_code.co_name
            lineno_val = tb.tb_lineno
            tb = tb.tb_next
        except Exception:
            break

        safe_mod = _UNSAFE_MOD_CHAR_RE.sub("_", str(raw_mod or "")).strip(".- ")[:_MAX_IDENT_LEN]
        if not safe_mod or _contains_host_token(safe_mod, user_tokens):
            safe_mod = "<module>"

        safe_func = _UNSAFE_FUNC_CHAR_RE.sub("_", str(raw_func or "")).strip(".- ")[:_MAX_IDENT_LEN]
        if not safe_func or _contains_host_token(safe_func, user_tokens):
            safe_func = "<func>"

        try:
            lineno = max(0, int(lineno_val))
        except (TypeError, ValueError):
            lineno = 0

        frames.append(f"{safe_mod}:{safe_func}:{lineno}")
    return frames


def _safe_stderr_write(message: str) -> None:
    stream = sys.stderr
    if stream is None:
        return
    try:
        stream.write(message)
        flush = getattr(stream, "flush", None)
        if callable(flush):
            flush()
    except (AttributeError, OSError, TypeError, UnicodeError, ValueError):
        return


def _prepare_crash_log_dir(log_dir: Union[str, Path, None]) -> Optional[Path]:
    if log_dir is None:
        return None
    try:
        dir_str = str(log_dir).strip()
        if not dir_str or "\x00" in dir_str:
            return None
        target_dir = Path(dir_str)
        if _has_symlink_in_chain(target_dir):
            return None
        target_dir.mkdir(parents=True, exist_ok=True)
        if _has_symlink_in_chain(target_dir) or not target_dir.is_dir():
            return None
        return target_dir
    except (OSError, TypeError, ValueError):
        return None


def _build_crash_payload(
    exc_type: Any,
    exc_value: Any = None,
    exc_tb: Any = None,
) -> tuple[datetime, dict[str, Any]]:
    now = datetime.now(timezone.utc)
    tb = exc_tb
    if tb is None and exc_value is not None:
        try:
            tb = getattr(exc_value, "__traceback__", None)
        except Exception:
            tb = None
    payload: dict[str, Any] = {
        "schema": _CRASH_SUMMARY_SCHEMA,
        "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "exception_type": _safe_exc_name(exc_type, exc_value),
        "frames": _extract_safe_frames(tb),
    }
    return now, payload


def _prune_old_crash_files(target_dir: Path) -> None:
    """Keep only the ``_MAX_CRASH_FILES_KEPT`` newest ``dibix_crash_*.json`` files."""
    try:
        entries = sorted(
            p
            for p in target_dir.iterdir()
            if p.name.startswith("dibix_crash_")
            and p.name.endswith(".json")
            and not p.is_symlink()
            and p.is_file()
        )
    except OSError:
        return
    if len(entries) <= _MAX_CRASH_FILES_KEPT:
        return
    for old_path in entries[:-_MAX_CRASH_FILES_KEPT]:
        try:
            os.unlink(os.fspath(old_path))
        except OSError:
            continue


def _write_crash_payload(
    log_dir: Union[str, Path],
    now: datetime,
    payload: dict[str, Any],
    *,
    enforce_cap: bool = False,
) -> Optional[Path]:
    global _CRASH_FILES_WRITTEN
    with _CRASH_LOCK:
        if enforce_cap and _CRASH_FILES_WRITTEN >= _MAX_CRASH_FILES_PER_PROCESS:
            return None
        target_dir = _prepare_crash_log_dir(log_dir)
        if target_dir is None:
            return None
        seq = next(_CRASH_SEQ)
        stamp = now.strftime("%Y%m%dT%H%M%S_%fZ")
        out_path = target_dir / f"dibix_crash_{stamp}_{os.getpid()}_{seq:06d}.json"
        if _has_symlink_in_chain(target_dir):
            return None
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        encoded = (json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
        try:
            fd = os.open(os.fspath(out_path), flags, 0o600)
        except (OSError, ValueError):
            return None
        write_ok = False
        try:
            view = memoryview(encoded)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("Short write")
                written += n
            write_ok = True
        except OSError:
            return None
        finally:
            try:
                os.close(fd)
            except OSError:
                write_ok = False
            if not write_ok:
                try:
                    os.unlink(os.fspath(out_path))
                except OSError:
                    write_ok = False
        if not write_ok:
            return None
        if enforce_cap:
            _CRASH_FILES_WRITTEN += 1
        _prune_old_crash_files(target_dir)
        return out_path


def write_sanitized_crash_summary(
    log_dir: Union[str, Path],
    exc_type: Any,
    exc_value: Optional[BaseException] = None,
    exc_tb: Any = None,
) -> Optional[Path]:
    """Write a crash JSON containing only ``exception_type`` and ``module:function:lineno`` frames."""
    now, payload = _build_crash_payload(exc_type, exc_value, exc_tb)
    return _write_crash_payload(log_dir, now, payload, enforce_cap=False)


def install_sanitized_excepthook(
    log_dir: Union[str, Path, None],
) -> Optional[Callable[[Any, BaseException, Any], None]]:
    """Install sanitized ``sys.excepthook`` and ``threading.excepthook`` into *log_dir*."""
    target_dir = _prepare_crash_log_dir(log_dir)
    if target_dir is None:
        return None

    with _CRASH_LOCK:
        cur_sys = sys.excepthook
        base_sys_hook = getattr(cur_sys, "_dibix_prev_hook", cur_sys)
        cur_thread = threading.excepthook
        base_thread_hook = getattr(cur_thread, "_dibix_prev_hook", cur_thread)

        def _handle_exception(
            exc_type: Any,
            exc_value: Any,
            exc_tb: Any,
            *,
            delegate: Any = None,
            ignore_system_exit: bool = False,
        ) -> None:
            if getattr(_HOOK_STATE, "active", False):
                return
            _HOOK_STATE.active = True
            try:
                is_kbd = isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt)
                if is_kbd:
                    if callable(delegate):
                        delegate(exc_type, exc_value, exc_tb)
                    return
                if ignore_system_exit and isinstance(exc_type, type) and issubclass(exc_type, SystemExit):
                    return
                now, payload = _build_crash_payload(exc_type, exc_value, exc_tb)
                _write_crash_payload(target_dir, now, payload, enforce_cap=True)
                _safe_stderr_write(f"[DIBIX Studio] Unhandled {payload['exception_type']}\n")
            except Exception:
                _safe_stderr_write("[DIBIX Studio] Unhandled Exception\n")
            finally:
                _HOOK_STATE.active = False

        def _sanitized_excepthook(exc_type: Any, exc_value: BaseException, exc_tb: Any) -> None:
            _handle_exception(exc_type, exc_value, exc_tb, delegate=base_sys_hook)

        def _sanitized_threading_excepthook(args: Any) -> None:
            try:
                exc_type = getattr(args, "exc_type", Exception)
                exc_value = getattr(args, "exc_value", None)
                exc_tb = getattr(args, "exc_traceback", None)
            except Exception:
                _safe_stderr_write("[DIBIX Studio] Unhandled Exception\n")
                return
            _handle_exception(
                exc_type,
                exc_value,
                exc_tb,
                delegate=base_thread_hook,
                ignore_system_exit=True,
            )

        _sanitized_excepthook._dibix_prev_hook = base_sys_hook  # type: ignore[attr-defined]
        _sanitized_threading_excepthook._dibix_prev_hook = base_thread_hook  # type: ignore[attr-defined]
        sys.excepthook = _sanitized_excepthook
        threading.excepthook = _sanitized_threading_excepthook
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
        if args.mode == "clinic" and args.case:
            raise ValueError("Clinic mode cannot auto-load a demo case")
        effective_mode = "audit" if args.mode == "clinic" else args.mode
        shell = self.shell
        chrome = getattr(self, "chrome", None)
        shell.chairside.advanced.setChecked(False)
        shell.set_workflow_mode(effective_mode)
        if chrome is not None:
            chrome.sync()
        if args.headless_smoke:
            self.window.show()
        else:
            self.window.showMaximized()
        self.slicer.app.processEvents()
        if args.case:
            shell.open_case(args.case, async_load=False)
            self.slicer.app.processEvents()
            session = shell.session
            if (getattr(session.demo_bundle, "case_key", None) != args.case
                    or session.demo_scene is None or not session.demo_scene.mesh_nodes
                    or session.demo_scene.volume_node.GetImageData() is None):
                raise RuntimeError("Demo load failed")
        if chrome is not None:
            chrome.sync()
        if (shell.session.workflow_mode != effective_mode or shell.chairside.advanced.checked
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
            _safe_stderr_write("Chairside startup or scene close failed. Check clinic_preflight.py.\n")
        else:
            print("Chairside scene closed OK", flush=True)
        self.slicer.util.exit(status)


def main(slicer, argv=None):
    global _chairside
    window = None
    log_dir = (os.environ.get(LOG_DIR_ENV) or "").strip() or None
    try:
        _bootstrap_app_paths(create_dirs=True)
        log_dir = (os.environ.get(LOG_DIR_ENV) or "").strip() or None
        if log_dir:
            install_sanitized_excepthook(log_dir)
        set_windows_app_user_model_id()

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
            write_sanitized_crash_summary(log_dir, type(exc), exc, exc.__traceback__)
        _safe_stderr_write("Chairside initialization failed. Check Slicer and demo bundles.\n")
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
