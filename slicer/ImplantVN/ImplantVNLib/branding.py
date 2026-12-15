"""Single source of truth for user-facing studio branding.

Separates visual brand identity (DITHABI / DIBIX Studio) from technical engine
identifiers (``ivn/``, ``slicer/ImplantVN/``, ``IMPLANTVN_*`` environment
variables, and CLI flags). Updating ``DEFAULT_BRAND`` updates window titles,
topbar badges, welcome banner, and footers across the Chairside shell in one
place without breaking technical contracts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class BrandConfig:
    """Immutable branding definition for the desktop dental studio shell."""

    publisher: str = "DITHABI"
    studio_name: str = "DIBIX Studio"
    implant_module: str = "DIBIX Implant"
    ortho_module: str = "DIBIX Ortho"
    guide_module: str = "DIBIX Guide"
    cad_module: str = "DIBIX CAD"
    ai_module: str = "DIBIX AI"
    window_title: str = "DIBIX Studio — Implant"
    tagline: str = "Digital Dentistry Suite"
    internal_engine: str = "ImplantVN"

    @property
    def topbar_title(self) -> str:
        """Compact module header shown on the left side of the top bar."""
        return f"{self.studio_name} · Implant"

    @property
    def research_badge_vi(self) -> str:
        """Persistent non-clinical disclaimer badge (never implies clearance)."""
        return f"{self.publisher} · Nguyên mẫu nghiên cứu (ESTIMATED)"

    @property
    def footer_title(self) -> str:
        """Footer identity line keeping brand and technical engine distinct."""
        return f"{self.publisher} · {self.studio_name} — {self.tagline}"

    @property
    def suite_modules(self) -> Tuple[str, ...]:
        """Display names of the modular suite shown on the studio welcome strip."""
        return (
            self.implant_module,
            self.ortho_module,
            self.guide_module,
            self.cad_module,
            self.ai_module,
        )

    def window_title_for(self, safe_case_label: Optional[str] = None) -> str:
        """Return a PHI-safe window title with an optional allowlisted case label."""
        if not safe_case_label or safe_case_label == "Chưa mở ca":
            return self.window_title
        return f"{self.window_title} · {safe_case_label}"


DEFAULT_BRAND = BrandConfig()


def get_brand() -> BrandConfig:
    """Return the active default brand configuration."""
    return DEFAULT_BRAND


__all__ = [
    "BrandConfig",
    "DEFAULT_BRAND",
    "get_brand",
]
