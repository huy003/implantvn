"""Cross-platform atomic file replacement with Windows sharing-violation retries.

Python 3.9+ standard library only. Retries transient ``os.replace`` failures
caused by Windows antivirus scanners, Defender, or indexers briefly holding a
file handle (``PermissionError`` or ``OSError`` with ``winerror`` 5 or 32).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Callable, Union

__all__ = [
    "RETRYABLE_WINERRORS",
    "atomic_replace_with_retry",
    "is_retryable_replace_error",
]

RETRYABLE_WINERRORS = frozenset({5, 32})
_ORIG_PATH_REPLACE = Path.replace
_PathLike = Union[str, os.PathLike]


def is_retryable_replace_error(exc: OSError) -> bool:
    """Return True for transient Windows sharing/access errors on ``os.replace``."""
    winerror = getattr(exc, "winerror", None)
    if winerror in RETRYABLE_WINERRORS:
        return True
    return isinstance(exc, PermissionError)


def atomic_replace_with_retry(
    src: _PathLike,
    dst: _PathLike,
    *,
    max_attempts: int = 5,
    delay_seconds: float = 0.15,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """Atomically replace ``dst`` with ``src``, retrying transient Windows locks.

    Retries up to ``max_attempts`` times (default 5) sleeping ``delay_seconds``
    between attempts on ``PermissionError`` or ``OSError`` with
    ``winerror in (5, 32)``. Non-retryable ``OSError`` fails immediately.
    """
    if (
        isinstance(max_attempts, bool)
        or type(max_attempts).__name__ == "bool_"
        or not isinstance(max_attempts, int)
        or max_attempts < 1
    ):
        raise ValueError(f"max_attempts must be a positive int, got {max_attempts!r}")
    if (
        isinstance(delay_seconds, bool)
        or type(delay_seconds).__name__ == "bool_"
        or not isinstance(delay_seconds, (int, float))
    ):
        raise ValueError(f"delay_seconds must be a finite non-negative number, got {delay_seconds!r}")
    try:
        delay_val = float(delay_seconds)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("delay_seconds overflows float64") from None
    if not math.isfinite(delay_val) or delay_val < 0.0:
        raise ValueError(f"delay_seconds must be a finite non-negative number, got {delay_val!r}")

    src_path = src if isinstance(src, Path) else Path(src)
    dst_path = dst if isinstance(dst, Path) else Path(dst)

    for attempt in range(1, max_attempts + 1):
        try:
            if Path.replace is not _ORIG_PATH_REPLACE:
                src_path.replace(dst_path)
            else:
                os.replace(src_path, dst_path)
            return dst_path
        except OSError as exc:
            if attempt >= max_attempts or not is_retryable_replace_error(exc):
                raise
            if delay_val > 0.0:
                sleep_fn(delay_val)
    return dst_path  # pragma: no cover - unreachable
