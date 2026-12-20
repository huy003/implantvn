"""Leaf helper to reveal an updated status widget inside its ancestor scroll area.

Avoids importing ``ImplantVNLib`` at module level and imports ``qt`` lazily so it
stays safe for pure-Python unit tests and avoids circular UI imports.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

_MAX_ANCESTOR_DEPTH = 64


def _is_mock_object(obj: Any) -> bool:
    """Return True for ``unittest.mock`` objects so ``parentWidget()`` never loops."""
    return obj is not None and type(obj).__module__.startswith("unittest.mock")


def _qt_is_visible(widget: Any) -> bool:
    """Return True only when *widget* is explicitly visible and not a mock."""
    if widget is None or _is_mock_object(widget):
        return False
    is_visible = getattr(widget, "isVisible", None)
    if callable(is_visible):
        return bool(is_visible())
    vis = getattr(widget, "visible", None)
    if callable(vis):
        return bool(vis())
    if isinstance(vis, bool):
        return vis
    return False


def _find_scroll_area(target: Any, qt_mod: Any) -> Tuple[Any, bool]:
    """Walk up ``parentWidget()`` to find the nearest scroll area.

    Returns ``(scroller, is_real_qscroll_area)``.
    """
    qscroll_cls = getattr(qt_mod, "QScrollArea", None) if qt_mod is not None else None
    cur = target
    seen = {id(cur)}
    for _ in range(_MAX_ANCESTOR_DEPTH):
        parent_fn = getattr(cur, "parentWidget", None)
        if not callable(parent_fn):
            break
        parent = parent_fn()
        if parent is None or _is_mock_object(parent) or id(parent) in seen:
            break
        seen.add(id(parent))
        is_real = isinstance(qscroll_cls, type) and isinstance(parent, qscroll_cls)
        if callable(getattr(parent, "ensureWidgetVisible", None)):
            return parent, is_real
        cur = parent
    return None, False


def _activate_widget_layout(widget: Any) -> None:
    if widget is None or _is_mock_object(widget):
        return
    update_geom = getattr(widget, "updateGeometry", None)
    if callable(update_geom):
        update_geom()
    layout_fn = getattr(widget, "layout", None)
    if callable(layout_fn):
        lay = layout_fn()
        if lay is not None and not _is_mock_object(lay):
            activate = getattr(lay, "activate", None)
            if callable(activate):
                activate()


def _activate_layout_for_reveal(target: Any, scroller: Any) -> None:
    _activate_widget_layout(target)
    parent_fn = getattr(target, "parentWidget", None)
    if callable(parent_fn):
        _activate_widget_layout(parent_fn())
    widget_fn = getattr(scroller, "widget", None)
    if callable(widget_fn):
        _activate_widget_layout(widget_fn())


def _call_ensure_visible(scroller: Any, target: Any, xmargin: int, ymargin: int) -> None:
    try:
        scroller.ensureWidgetVisible(target, int(xmargin), int(ymargin))
    except TypeError:
        scroller.ensureWidgetVisible(target)


def reveal_widget_in_scroll(
    target: Any,
    *,
    xmargin: int = 0,
    ymargin: int = 24,
    guard: Optional[Callable[[], Any]] = None,
) -> bool:
    """Scroll *target*'s nearest ancestor scroll area so it is visible.

    Enforces three gates before scrolling:
    1. Optional ``guard()`` evaluates truthy.
    2. ``target`` is visibly shown (never steals scroll from another step/tab).
    3. Layout geometry is activated before ``ensureWidgetVisible`` (and a single
       ``QTimer.singleShot(0, ...)`` pass is scheduled only for real ``QScrollArea``).
    """
    if target is None or _is_mock_object(target):
        return False
    if guard is not None and not bool(guard()):
        return False
    if not _qt_is_visible(target):
        return False
    try:
        import qt as qt_mod  # type: ignore[import-not-found]
    except ImportError:
        qt_mod = None
    scroller, is_real_qscroll = _find_scroll_area(target, qt_mod)
    if scroller is None:
        return False

    def _reveal() -> bool:
        if _is_mock_object(target) or _is_mock_object(scroller):
            return False
        if guard is not None and not bool(guard()):
            return False
        if not _qt_is_visible(target):
            return False
        _activate_layout_for_reveal(target, scroller)
        _call_ensure_visible(scroller, target, xmargin, ymargin)
        return True

    if not _reveal():
        return False
    if is_real_qscroll and qt_mod is not None:
        single_shot = getattr(getattr(qt_mod, "QTimer", None), "singleShot", None)
        if callable(single_shot):
            def _deferred_reveal() -> None:
                try:
                    _reveal()
                except RuntimeError:
                    return

            single_shot(0, _deferred_reveal)
    return True
