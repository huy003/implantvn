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
class StudioAppDescriptor:
    """Immutable descriptor for an application module inside DIBIX Studio.

    Separates user-facing brand labels from technical Slicer module keys so
    the top bar can switch between ecosystem modules without embedding PHI.
    """

    app_id: str
    display_name: str
    module_key: str
    description_vi: str
    available_by_default: bool = False
    status_vi: str = ""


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

    @property
    def app_descriptors(self) -> Tuple[StudioAppDescriptor, ...]:
        """Descriptors for the top-bar ecosystem switcher (Implant | Ortho)."""
        return (
            StudioAppDescriptor(
                app_id="implant",
                display_name=self.implant_module,
                module_key="ImplantVN",
                description_vi=(
                    "Lập kế hoạch cấy ghép implant 3D, phân tích giải phẫu và máng phẫu thuật "
                    "(nguyên mẫu nghiên cứu)."
                ),
                available_by_default=True,
                status_vi="Đang hoạt động",
            ),
            StudioAppDescriptor(
                app_id="ortho",
                display_name=self.ortho_module,
                module_key="DIBIXOrtho",
                description_vi=(
                    "Lập kế hoạch chỉnh nha & khay trong suốt 3D trong hệ sinh thái "
                    f"{self.studio_name} (phân hệ mở rộng giai đoạn sau — nguyên mẫu nghiên cứu)."
                ),
                available_by_default=False,
                status_vi="Phân hệ mở rộng giai đoạn sau (chưa kích hoạt)",
            ),
        )

    def window_title_for(self, safe_case_label: Optional[str] = None) -> str:
        """Return a PHI-safe window title with an optional allowlisted case label."""
        if not safe_case_label or safe_case_label == "Chưa mở ca":
            return self.window_title
        return f"{self.window_title} · {safe_case_label}"


DEFAULT_BRAND = BrandConfig()

IMPLANT_MODULE_DESCRIPTOR = DEFAULT_BRAND.app_descriptors[0]
ORTHO_MODULE_DESCRIPTOR = DEFAULT_BRAND.app_descriptors[1]
STUDIO_APP_DESCRIPTORS: Tuple[StudioAppDescriptor, ...] = DEFAULT_BRAND.app_descriptors


def get_brand() -> BrandConfig:
    """Return the active default brand configuration."""
    return DEFAULT_BRAND


__all__ = [
    "BrandConfig",
    "DEFAULT_BRAND",
    "IMPLANT_MODULE_DESCRIPTOR",
    "ORTHO_MODULE_DESCRIPTOR",
    "STUDIO_APP_DESCRIPTORS",
    "StudioAppDescriptor",
    "get_brand",
]
