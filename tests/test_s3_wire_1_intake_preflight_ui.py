"""Offline & fake-Qt tests for S3-WIRE-1 (DoD #1 Clinic CBCT/IOS Intake Preflight UI Wiring).

Covers:
- MeshIOPanel and RealSetupDialog collapsible Vietnamese preflight card
- DICOM CBCT PASS / WARN / BLOCK + multi-series explicit selection + real temp pydicom folder
- IOS mesh preflight + non-destructive 1-click preview/apply/revert (caller arrays unmutated)
- Strict zero-PHI / zero-UID / zero-path / F06 lock sanitization via ivn.phi_f06_guard
- PythonQt property-vs-method safety (non-callable properties AND callable methods)
- Lifecycle cleanup (failed import, close, switch, dispose) and gate immutability
- Zero sys.modules contamination so test_v2_222_doctor_qa_e2e.py stays clean
- Python 3.9 AST, zero bare except, check_portability, and check_windows_readiness --strict
"""
from __future__ import annotations

import ast
import copy
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, List, Optional, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SLICER_PKG) not in sys.path:
    sys.path.insert(0, str(SLICER_PKG))

from ImplantVNLib.logic.demo_case import MeshData  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ivn import clinic_intake_hardening as cih  # noqa: E402
from ivn.mesh_io import write_mesh  # noqa: E402

_CONTAMINATING_EXACT = ("qt", "ctk", "slicer")
_CONTAMINATING_PREFIX = "ImplantVNLib.ui"


@pytest.fixture(scope="module")
def ui_mods() -> Any:
    """Import UI modules lazily and clean up sys.modules on module teardown.

    Ensures test_v2_222_doctor_qa_e2e.py never sees qt/ctk/slicer/ImplantVNLib.ui.*
    left behind in sys.modules when multiple test files run in one pytest process.
    """
    saved_keys = set(sys.modules.keys())
    saved_exact = {k: sys.modules[k] for k in _CONTAMINATING_EXACT if k in sys.modules}
    from ImplantVNLib.ui import mesh_io_panel, real_setup_dialog  # noqa: PLC0415

    try:
        yield NS(
            mesh_io_panel=mesh_io_panel,
            real_setup_dialog=real_setup_dialog,
            PREFLIGHT_SECTION_TITLE=mesh_io_panel.PREFLIGHT_SECTION_TITLE,
            MeshIOPanel=mesh_io_panel.MeshIOPanel,
            _qt_call_or_prop=mesh_io_panel._qt_call_or_prop,
            _qt_read_checked=mesh_io_panel._qt_read_checked,
            sanitize_preflight_display_text=mesh_io_panel.sanitize_preflight_display_text,
        )
    finally:
        for key in list(sys.modules.keys()):
            if key in saved_keys:
                continue
            if key in _CONTAMINATING_EXACT or key.startswith(_CONTAMINATING_PREFIX):
                sys.modules.pop(key, None)
        for key, mod in saved_exact.items():
            sys.modules[key] = mod


# ---------------------------------------------------------------------------
# Synthetic geometry & DICOM helpers
# ---------------------------------------------------------------------------
def _analytic_box(
    dx: float = 40.0,
    dy: float = 30.0,
    dz: float = 20.0,
    origin: Tuple[float, float, float] = (-20.0, -15.0, -10.0),
) -> Tuple[np.ndarray, np.ndarray]:
    ox, oy, oz = origin
    v = np.array(
        [
            [ox, oy, oz],
            [ox + dx, oy, oz],
            [ox + dx, oy + dy, oz],
            [ox, oy + dy, oz],
            [ox, oy, oz + dz],
            [ox + dx, oy, oz + dz],
            [ox + dx, oy + dy, oz + dz],
            [ox, oy + dy, oz + dz],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return v, f


def _make_cbct_headers(
    n_slices: int = 6,
    *,
    dz: float = 0.3,
    spacing: Tuple[float, float] = (0.3, 0.3),
    manufacturer: str = "Vatech",
    modality: str = "CT",
    series_uid_hash: Optional[str] = None,
    gantry_tilt_deg: float = 0.0,
    iop: Tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    z_positions: Optional[List[float]] = None,
    instance_numbers: Optional[List[Optional[int]]] = None,
    rescale_slope: Optional[float] = 1.0,
    rescale_intercept: Optional[float] = -1000.0,
    lossy: bool = False,
) -> List[cih.DicomSliceHeader]:
    zs = z_positions if z_positions is not None else [i * dz for i in range(n_slices)]
    insts = instance_numbers if instance_numbers is not None else [i + 1 for i in range(n_slices)]
    out: List[cih.DicomSliceHeader] = []
    for idx, (z, inst) in enumerate(zip(zs, insts)):
        out.append(
            cih.DicomSliceHeader(
                instance_number=inst,
                image_position_patient_mm=(0.0, 0.0, float(z)),
                image_orientation_patient=iop,
                pixel_spacing_mm=spacing,
                slice_thickness_mm=dz,
                rows=64,
                cols=64,
                modality=modality,
                manufacturer=manufacturer,
                rescale_slope=rescale_slope,
                rescale_intercept=rescale_intercept,
                gantry_tilt_deg=gantry_tilt_deg,
                series_uid_hash=series_uid_hash,
                lossy_compression=lossy,
            )
        )
    return out


def _write_synthetic_dicom_slice(
    path: Path,
    *,
    instance_number: int,
    z_mm: float,
    series_uid: str = "1.2.826.0.1.3680043.8.498.11111111",
    sop_uid_suffix: int = 1,
    manufacturer: str = "Vatech",
    patient_name: str = "Nguyen^Van^An",
    patient_id: str = "079090012345",
    dz: float = 0.3,
) -> None:
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = f"{series_uid}.{sop_uid_suffix}"
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = "1.2.826.0.1.3680043.8.498.99999999"
    ds.SeriesInstanceUID = series_uid
    ds.Modality = "CT"
    ds.Manufacturer = manufacturer
    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.InstanceNumber = instance_number
    ds.ImagePositionPatient = [0.0, 0.0, float(z_mm)]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = [0.3, 0.3]
    ds.SliceThickness = float(dz)
    ds.Rows = 8
    ds.Columns = 8
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = -1000.0
    ds.PixelData = np.zeros((8, 8), dtype=np.int16).tobytes()
    pydicom.dcmwrite(str(path), ds, enforce_file_format=True)


# ---------------------------------------------------------------------------
# Minimal fake PythonQt widgets (property-style AND method-style)
# ---------------------------------------------------------------------------
class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: List[Any] = []

    def connect(self, fn: Any) -> None:
        self._cbs.append(fn)

    def emit(self, *args: Any) -> None:
        for fn in list(self._cbs):
            fn(*args)


class _FakeWidget:
    def __init__(self, text: Any = "", _parent: Any = None) -> None:
        self._text = str(text) if isinstance(text, str) else ""
        self._visible = True
        self._enabled = True
        self._checked = False
        self._collapsed = False
        self._object_name = ""
        self._tooltip = ""
        self._stylesheet = ""
        self._word_wrap = False
        self._plain_text_fmt = None
        self.clicked = _FakeSignal()
        self.toggled = _FakeSignal()
        self._parent = _parent

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, val: str) -> None:
        self._text = str(val)

    @property
    def visible(self) -> bool:
        return self._visible

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def checked(self) -> bool:
        return self._checked

    @property
    def collapsed(self) -> bool:
        return self._collapsed

    @collapsed.setter
    def collapsed(self, val: bool) -> None:
        self._collapsed = bool(val)

    def setCollapsed(self, val: bool) -> None:
        target = bool(val)
        if self._collapsed != target:
            self._collapsed = target
            self.toggled.emit(not target)

    def setText(self, text: str) -> None:
        self._text = str(text)

    def setPlaceholderText(self, _text: str) -> None:
        pass

    def setTextFormat(self, fmt: Any) -> None:
        self._plain_text_fmt = fmt

    def setObjectName(self, name: str) -> None:
        self._object_name = str(name)

    def setToolTip(self, tip: str) -> None:
        self._tooltip = str(tip)

    def setStyleSheet(self, qss: str) -> None:
        self._stylesheet = str(qss)

    def setWordWrap(self, flag: bool) -> None:
        self._word_wrap = bool(flag)

    def setCheckable(self, _flag: bool) -> None:
        pass

    def setChecked(self, flag: bool) -> None:
        target = bool(flag)
        if self._checked != target:
            self._checked = target
            self.toggled.emit(target)

    def isChecked(self) -> bool:
        return self._checked

    def setVisible(self, vis: bool) -> None:
        self._visible = bool(vis)

    def setEnabled(self, en: bool) -> None:
        self._enabled = bool(en)

    def setMinimumHeight(self, _h: int) -> None:
        pass

    def setWindowTitle(self, _t: str) -> None:
        pass

    def setModal(self, _f: bool) -> None:
        pass

    def resize(self, _w: int, _h: int) -> None:
        pass

    def clear(self) -> None:
        self._text = ""

    def hide(self) -> None:
        self._visible = False

    def close(self) -> None:
        pass

    def reject(self) -> None:
        pass

    def parent(self) -> Any:
        return self._parent


class _FakeComboBox(_FakeWidget):
    def __init__(self, _parent: Any = None) -> None:
        super().__init__("", _parent)
        self._items: List[Tuple[str, Any]] = []
        self._index: int = -1
        self._blocked: bool = False
        self.currentIndexChanged = _FakeSignal()

    @property
    def count(self) -> int:
        return len(self._items)

    @property
    def currentIndex(self) -> int:
        return self._index

    @currentIndex.setter
    def currentIndex(self, val: int) -> None:
        self._index = int(val)

    @property
    def currentText(self) -> str:
        if 0 <= self._index < len(self._items):
            return self._items[self._index][0]
        return ""

    @property
    def currentData(self) -> Any:
        if 0 <= self._index < len(self._items):
            return self._items[self._index][1]
        return None

    def blockSignals(self, flag: bool) -> None:
        self._blocked = bool(flag)

    def clear(self) -> None:
        self._items.clear()
        self._index = -1

    def addItem(self, label: str, data: Any = None) -> None:
        self._items.append((str(label), data))
        if self._index < 0:
            self._index = 0

    def findText(self, text: str) -> int:
        for i, (lbl, _d) in enumerate(self._items):
            if lbl == text:
                return i
        return -1

    def setCurrentIndex(self, idx: int) -> None:
        if -1 <= idx < len(self._items):
            self._index = idx
            if not self._blocked:
                self.currentIndexChanged.emit(idx)


class _FakeTable(_FakeWidget):
    def __init__(self, _rows: int = 0, _cols: int = 0) -> None:
        super().__init__()
        self._rows = int(_rows)

    @property
    def rowCount(self) -> int:
        return self._rows

    def setColumnCount(self, _n: int) -> None:
        pass

    def setHorizontalHeaderLabels(self, _labels: Any) -> None:
        pass

    def setEditTriggers(self, _v: Any) -> None:
        pass

    def setSelectionBehavior(self, _v: Any) -> None:
        pass

    def setAlternatingRowColors(self, _v: bool) -> None:
        pass

    def verticalHeader(self) -> Any:
        return NS(hide=lambda: None)

    def horizontalHeader(self) -> Any:
        return NS(setStretchLastSection=lambda _f: None)

    def setColumnWidth(self, _c: int, _w: int) -> None:
        pass

    def setRowCount(self, n: int) -> None:
        self._rows = int(n)

    def setItem(self, _r: int, _c: int, _item: Any) -> None:
        pass

    def resizeRowsToContents(self) -> None:
        pass


class _FakeLayout:
    def __init__(self, _parent: Any = None) -> None:
        self.items: List[Any] = []

    def addWidget(self, w: Any, *_args: Any) -> None:
        self.items.append(("widget", w))

    def addLayout(self, lay: Any) -> None:
        self.items.append(("layout", lay))

    def addRow(self, *args: Any) -> None:
        self.items.append(("row", args))

    def addStretch(self, _s: int = 1) -> None:
        pass


def _make_fake_qt(*, include_groupbox: bool = True) -> Any:
    ns_kwargs: dict[str, Any] = {
        "QApplication": NS(instance=lambda: object()),
        "QDialog": _FakeWidget,
        "QWidget": _FakeWidget,
        "QLabel": _FakeWidget,
        "QPushButton": _FakeWidget,
        "QCheckBox": _FakeWidget,
        "QLineEdit": _FakeWidget,
        "QComboBox": _FakeComboBox,
        "QTableWidget": _FakeTable,
        "QTableWidgetItem": _FakeWidget,
        "QHBoxLayout": _FakeLayout,
        "QVBoxLayout": _FakeLayout,
        "QFormLayout": _FakeLayout,
        "QAbstractItemView": NS(NoEditTriggers=0, SelectRows=1),
        "Qt": NS(PlainText=0),
    }
    if include_groupbox:
        ns_kwargs["QGroupBox"] = _FakeWidget
    return NS(**ns_kwargs)


# ---------------------------------------------------------------------------
# 1. PythonQt property-vs-method safety & sanitizer zero-PHI tests
# ---------------------------------------------------------------------------
def test_pythonqt_helpers_support_both_properties_and_callables(ui_mods: Any) -> None:
    prop_obj = NS(rowCount=5, text="ok", count=2, checked=True)
    call_obj = NS(rowCount=lambda: 7, text=lambda: "hi", count=lambda: 3, isChecked=lambda: False)
    assert ui_mods._qt_call_or_prop(prop_obj, "rowCount", 0) == 5
    assert ui_mods._qt_call_or_prop(prop_obj, "text", "") == "ok"
    assert ui_mods._qt_call_or_prop(prop_obj, "count", 0) == 2
    assert ui_mods._qt_read_checked(prop_obj, False) is True
    assert ui_mods._qt_call_or_prop(call_obj, "rowCount", 0) == 7
    assert ui_mods._qt_call_or_prop(call_obj, "text", "") == "hi"
    assert ui_mods._qt_call_or_prop(call_obj, "count", 0) == 3
    assert ui_mods._qt_read_checked(call_obj, True) is False
    assert ui_mods._qt_call_or_prop(None, "text", "fallback") == "fallback"


def test_sanitize_preflight_display_text_zero_phi_and_preserves_geometry_warnings(ui_mods: Any) -> None:
    posix_secret = "/".join(("", "Users", "secret_doc", "patient_cbct.dcm"))
    win_secret = chr(92).join(("C:", "Users", "secret_doc", "scan.stl"))
    raw_uid = "1.2.840.113619.2.55.3.604688"
    dirty_cases = [
        (f"Error reading {posix_secret}", ("secret_doc", "patient_cbct.dcm")),
        (f"Error reading {win_secret}", ("secret_doc", "scan.stl")),
        ("Lỗi đọc /" + "Users/My Clinic Alpha/file.dcm", ("My Clinic", "Clinic", "Alpha", "file.dcm")),
        ("Lỗi đọc C:" + chr(92) + "My Secret Clinic" + chr(92) + "scan 01.dcm", ("Secret", "Clinic", "01.dcm")),
        ("Lỗi đọc " + chr(92) * 2 + "SERVER" + chr(92) + "Patient Share" + chr(92) + "a b" + chr(92) + "c.dcm", ("SERVER", "Share", "c.dcm")),
        ("Lỗi đọc " + chr(92) * 2 + "?" + chr(92) + "C:" + chr(92) + "Clinic Data" + chr(92) + "scan 1.stl", ("Clinic", "Data", "scan 1.stl")),
        ("file://" + "/".join(("", "Users", "Dr%20Huy", "My%20Scan.dcm")), ("Dr%20Huy", "My%20Scan.dcm")),
        ("file://" + "/".join(("", "C:", "Clinic Data", "scan.stl")), ("Clinic", "Data", "scan.stl")),
        ("~" + "/".join(("", "My Secret Folder", "scan.dcm")), ("Secret", "Folder", "scan.dcm")),
        ("Error: /secret_root/john smith/scan.bin", ("secret_root", "john", "scan.bin")),
        ("Bare file: patient_scan_01.dcm", ("patient_scan_01.dcm",)),
        (f"UID={raw_uid}", (raw_uid,)),
        ("Bệnh nhân: Nguyễn Văn An", ("Nguyễn Văn An",)),
        ("Bidi \u202eNguyen^Van^An", ("\u202e", "Nguyen^Van^An")),
        ("Tag (0010,0010) PatientName=Smith^John", ("Smith^John", "(0010,0010)")),
        ("StudyDescription=Tran^Thi^Bich (0008,1030)", ("Tran^Thi^Bich", "(0008,1030)")),
        ("CCCD: 079090012345 · SĐT: 0912345678", ("079090012345", "0912345678")),
        ("Email: leaked@clinic.vn", ("leaked@clinic.vn",)),
        ("Measured bone density 450 HU Misch D2", ("450 HU", "Misch D2")),
        ("H.U. 600 GV=350 xương loại D2 mật độ xương", ("H.U.", "GV=350", "xương loại D2", "mật độ xương")),
    ]
    for raw, secrets in dirty_cases:
        cleaned = ui_mods.sanitize_preflight_display_text(raw)
        for sec in secrets:
            assert sec not in cleaned, f"Leaked {sec!r} in {cleaned!r}"

    # Benign technical geometry warnings must stay readable (no <tệp đã chọn> mangling)
    for benign in (
        "Đã loại bỏ 2 mặt suy biến (trùng đỉnh: 1, diện tích=0: 1).",
        "Phát hiện 3 cạnh non-manifold (>2 mặt dùng chung cạnh).",
        "RescaleSlope/RescaleIntercept thay đổi giữa các lát cắt trong series.",
        "Đã loại bỏ 2 đỉnh và 1 mặt chứa NaN/Inf.",
        "Kích thước voxel ngoài miền CBCT/CT thường gặp [0.05, 5] mm.",
        "Đã hàn 4 đỉnh trùng/gần trùng (phổ biến với tệp STL rời cạnh).",
    ):
        assert ui_mods.sanitize_preflight_display_text(benign) == benign


# ---------------------------------------------------------------------------
# 2. MeshIOPanel collapsible preflight card (CTK & QGroupBox + headless)
# ---------------------------------------------------------------------------
def test_mesh_io_panel_preflight_ctk_collapsible_dicom_and_ios(
    ui_mods: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mesh_io_panel = ui_mods.mesh_io_panel
    MeshIOPanel = ui_mods.MeshIOPanel
    PREFLIGHT_SECTION_TITLE = ui_mods.PREFLIGHT_SECTION_TITLE
    monkeypatch.setattr(mesh_io_panel, "qt", _make_fake_qt(include_groupbox=True))
    monkeypatch.setattr(mesh_io_panel, "ctk", NS(ctkCollapsibleButton=_FakeWidget))
    monkeypatch.setattr(mesh_io_panel, "slicer", None)

    bv, bf = _analytic_box(40.0, 30.0, 20.0)
    session = ShellSession(case_id="S3W1-CASE", site_fdi=46, pathway="mandible", workflow_mode="audit")
    session.demo_bundle = NS(
        case_key="s3w1_a",
        case_id="S3W1-CASE",
        meshes=[MeshData(name="Synthetic_IOS", vertices_lps=bv, faces=bf)],
    )
    graph = session.gate.graph
    before_graph = copy.deepcopy(vars(graph))

    panel = MeshIOPanel(session=session)
    assert panel.preflight_box is not None
    assert panel.preflight_box.text == PREFLIGHT_SECTION_TITLE
    assert panel.preflight_box.collapsed is True
    assert panel.preflight_expanded is False
    assert panel.preflight_badge_label._word_wrap is True
    assert panel.preflight_summary_label._word_wrap is True
    assert panel.preflight_badge_label._plain_text_fmt == 0
    assert panel.preflight_summary_label._plain_text_fmt == 0
    assert panel.preflight_apply_repair_button.enabled is False
    assert panel.preflight_revert_repair_button.enabled is False

    # Expanding via toggled signal updates state cleanly
    panel.preflight_box.setCollapsed(False)
    assert panel.preflight_expanded is True

    # 1) Clean CBCT series -> PASS + explicit F06 GV_uncalibrated lock
    v_pass = panel.run_dicom_headers_preflight(_make_cbct_headers(6, dz=0.3))
    assert v_pass.verdict == "PASS"
    assert panel.last_cbct_preflight is not None
    assert panel.last_cbct_preflight.hu_calibrated is False
    assert panel.last_cbct_preflight.f06_block_quantitative_hu is True
    assert "GV_uncalibrated" in v_pass.format_card_text()
    assert "ĐẠT (PASS)" in panel.preflight_badge_label.text

    # 2) Messy reordered + anisotropic + lossy series -> WARN
    messy_headers = _make_cbct_headers(
        6,
        dz=0.9,
        spacing=(0.25, 0.25),
        z_positions=[0.9, 0.0, 2.7, 1.8, 4.5, 3.6],
        instance_numbers=[1, 2, 3, 4, 5, 6],
        rescale_slope=None,
        rescale_intercept=None,
        lossy=True,
    )
    v_warn = panel.run_dicom_headers_preflight(messy_headers)
    assert v_warn.verdict == "WARN"
    assert "SLICES_REORDERED_BY_PROJECTED_Z" in v_warn.warning_codes
    assert "ANISOTROPIC_SPACING_WARNING" in v_warn.warning_codes
    assert "LOSSY_COMPRESSION" in v_warn.warning_codes
    assert "CẢNH BÁO (WARN)" in panel.preflight_badge_label.text

    # 3) Multi-series headers -> WARN asking explicit selection (never silent auto-pick)
    h_a = cih.hash_series_uid("1.2.826.0.1.3680043.8.498.2001")
    h_b = cih.hash_series_uid("1.2.826.0.1.3680043.8.498.2002")
    multi_headers = _make_cbct_headers(4, dz=0.3, series_uid_hash=h_a) + _make_cbct_headers(
        5, dz=0.4, series_uid_hash=h_b
    )
    v_multi = panel.run_dicom_headers_preflight(multi_headers)
    assert v_multi.verdict == "WARN"
    assert v_multi.reason_code == "MULTIPLE_SERIES_SELECT_REQUIRED"
    assert panel.last_cbct_preflight is None
    assert panel.preflight_series_combo.visible is True
    assert panel.preflight_series_combo.count == 2
    assert "1.2.826" not in panel.preflight_summary_label.text

    # Selecting series B explicitly re-audits to PASS
    v_sel_b = panel.select_preflight_series(h_b)
    assert v_sel_b is not None and v_sel_b.verdict == "PASS"
    assert panel.last_cbct_preflight is not None and panel.last_cbct_preflight.n_slices == 5

    # 4) Blocked CBCT series (gantry tilt & missing gap & invalid IOP) -> BLOCK & clears stale headers
    for bad_headers, expected_code in (
        (_make_cbct_headers(5, gantry_tilt_deg=5.0), "GANTRY_TILT_UNSUPPORTED"),
        (_make_cbct_headers(5, z_positions=[0.0, 0.3, 0.6, 1.8, 2.1]), "MISSING_SLICE_GAP"),
        (_make_cbct_headers(5, iop=(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)), "INVALID_IOP"),
    ):
        v_blk = panel.run_dicom_headers_preflight(bad_headers)
        assert v_blk.verdict == "BLOCK"
        assert v_blk.reason_code == expected_code
        assert panel._preflight_series_headers is None
        assert panel.select_preflight_series(h_b) is None
        assert "CHẶN (BLOCK)" in panel.preflight_badge_label.text

    # 5) Real temp pydicom folder with PHI + symlink rejection
    dcm_dir = tmp_path / "Ca Mẫu Tiếng Việt"
    dcm_dir.mkdir()
    for i in range(4):
        _write_synthetic_dicom_slice(
            dcm_dir / f"slice_{i:02d}.dcm",
            instance_number=i + 1,
            z_mm=i * 0.3,
            sop_uid_suffix=i + 1,
            patient_name="Tran^Thi^Bich",
            patient_id="079111222333",
        )
    v_dir = panel.run_dicom_preflight(dcm_dir)
    assert v_dir is not None and v_dir.verdict == "PASS"
    card_text = panel.preflight_summary_label.text
    for secret in ("Tran^Thi^Bich", "079111222333", str(dcm_dir), "1.2.826.0.1.3680043"):
        assert secret not in card_text

    if hasattr(os, "symlink"):
        sym_dir = tmp_path / "SECRET_SYM_FOLDER"
        sym_dir.mkdir()
        target_dcm = dcm_dir / "slice_00.dcm"
        os.symlink(target_dcm, sym_dir / "link.dcm")
        v_sym = panel.run_dicom_preflight(sym_dir)
        assert v_sym is not None and v_sym.verdict == "BLOCK"
        assert v_sym.reason_code == "SYMLINK_OR_REPARSE_POINT_REJECTED"
        assert "SECRET_SYM_FOLDER" not in panel.preflight_summary_label.text

    # 6) ReviewGraph MUST remain completely untouched
    assert session.gate.graph is graph
    assert vars(graph) == before_graph
    panel.dispose()


def test_mesh_io_panel_ios_non_destructive_repair_and_lifecycle_purge(
    ui_mods: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mesh_io_panel = ui_mods.mesh_io_panel
    MeshIOPanel = ui_mods.MeshIOPanel
    monkeypatch.setattr(mesh_io_panel, "qt", _make_fake_qt(include_groupbox=True))
    monkeypatch.setattr(mesh_io_panel, "ctk", None)
    monkeypatch.setattr(mesh_io_panel, "slicer", None)

    bv, bf = _analytic_box(40.0, 30.0, 20.0, origin=(0.0, 0.0, 0.0))
    # Build messy mesh: inverted winding + NaN vertex + degenerate triangle + tiny stray triangle
    inv_f = bf[:, [0, 2, 1]].copy()
    messy_v = np.vstack(
        [
            bv,
            np.array([[np.nan, 0.0, 0.0]], dtype=np.float64),
            np.array([[100.0, 100.0, 100.0], [100.2, 100.0, 100.0], [100.0, 100.2, 100.0]], dtype=np.float64),
        ]
    )
    messy_f = np.vstack(
        [
            inv_f,
            np.array([[0, 1, 8], [0, 0, 1], [9, 10, 11]], dtype=np.int64),
        ]
    )
    orig_v_snapshot = messy_v.copy()
    orig_f_snapshot = messy_f.copy()

    session = ShellSession(case_id="S3W1-IOS", site_fdi=46, pathway="mandible", workflow_mode="audit")
    session.demo_bundle = NS(
        case_key="s3w1_ios",
        case_id="S3W1-IOS",
        meshes=[MeshData(name="Messy_IOS", vertices_lps=messy_v, faces=messy_f)],
    )
    panel = MeshIOPanel(session=session)
    # Verify QGroupBox fallback collapsed by default
    assert panel.preflight_box.checked is False
    assert panel.preflight_body.visible is False
    panel.set_preflight_expanded(True)
    assert panel.preflight_body.visible is True

    # Preview non-destructive repair
    v_prev = panel.on_preview_ios_repair_clicked()
    assert v_prev is not None and v_prev.verdict == "WARN"
    assert panel.last_ios_preflight is not None
    assert panel.last_ios_preflight.removed_nonfinite_vertices == 1
    assert panel.last_ios_preflight.removed_degenerate_faces == 1
    assert panel.last_ios_preflight.removed_fragments_count == 1
    assert panel.last_ios_preflight.winding_flipped is True
    assert panel.preflight_apply_repair_button.enabled is True
    # Caller arrays MUST NOT be mutated!
    np.testing.assert_array_equal(np.isnan(messy_v), np.isnan(orig_v_snapshot))
    np.testing.assert_array_equal(messy_f, orig_f_snapshot)

    # Apply non-destructive repair & verify active source uses repaired clean box
    assert panel.on_apply_ios_repair_clicked() is True
    assert panel.last_repaired_mesh is not None
    assert panel.preflight_revert_repair_button.enabled is True
    assert "ĐÃ ÁP DỤNG BẢN SỬA" in panel.preflight_summary_label.text
    out_ply = tmp_path / "repaired_out.ply"
    exp = panel.on_export_clicked(out_ply)
    assert exp is not None
    assert exp.reloaded.qc["n_vertices"] == 8
    assert exp.reloaded.qc["n_faces"] == 12
    assert exp.reloaded.qc["signed_volume_mm3"] == pytest.approx(24000.0, abs=1e-6)

    # Revert returns to original source cleanly
    assert panel.on_revert_ios_repair_clicked() is True
    assert panel.last_repaired_mesh is None
    assert panel.preflight_apply_repair_button.enabled is False
    assert panel.preflight_revert_repair_button.enabled is False

    # Extreme unit scale (meters) & split arch -> BLOCK, apply disabled
    v_m, f_m = _analytic_box(0.04, 0.03, 0.02)
    v_scale_blk = panel.on_preview_ios_repair_clicked(vertices_lps=v_m, faces=f_m)
    assert v_scale_blk is not None and v_scale_blk.verdict == "BLOCK"
    assert v_scale_blk.reason_code == "SUSPECT_UNIT_SCALE_NOT_MM"
    assert panel.preflight_apply_repair_button.enabled is False

    bv2, bf2 = _analytic_box(40.0, 30.0, 20.0, origin=(100.0, 0.0, 0.0))
    split_v = np.vstack([bv, bv2])
    split_f = np.vstack([bf, bf2 + len(bv)])
    v_split_blk = panel.on_preview_ios_repair_clicked(vertices_lps=split_v, faces=split_f)
    assert v_split_blk is not None and v_split_blk.verdict == "BLOCK"
    assert v_split_blk.reason_code == "REMOVED_AREA_RATIO_EXCEEDED"
    assert panel.preflight_apply_repair_button.enabled is False

    # si=None when check_self_intersections disabled (never fabricates 0!)
    panel.check_self_intersections = False
    v_nosi = panel.on_preview_ios_repair_clicked(vertices_lps=bv, faces=bf)
    assert v_nosi is not None and v_nosi.verdict == "WARN"
    assert panel.last_ios_preflight is not None and panel.last_ios_preflight.self_intersection_count is None
    assert "chưa kiểm / không xác định (None)" in v_nosi.format_card_text()

    # Switching case or failed import purges preflight & repair state completely
    panel.check_self_intersections = True
    assert panel.on_preview_ios_repair_clicked(vertices_lps=bv, faces=bf) is not None
    assert panel.on_apply_ios_repair_clicked() is True
    session.demo_bundle = NS(case_key="s3w1_other", case_id="OTHER", meshes=[])
    assert panel.on_apply_ios_repair_clicked() is False
    assert panel.last_repaired_mesh is None
    assert panel.last_preflight_verdict is not None and panel.last_preflight_verdict.verdict == "IDLE"
    panel.dispose()


# ---------------------------------------------------------------------------
# 3. RealSetupDialog Step 1 preflight (minimal fake_qt & unlock gate lock)
# ---------------------------------------------------------------------------
def test_real_setup_dialog_preflight_minimal_fake_qt_and_keeps_unlock_locked(
    ui_mods: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_setup_dialog = ui_mods.real_setup_dialog
    monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(tmp_path / "missing_catalog.local.json"))
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(tmp_path / "missing_unlock.local.json"))
    # Minimal fake_qt without QGroupBox/QWidget/ctk (matches test_s3_cat_3_multi_catalog_t24.py)
    monkeypatch.setitem(sys.modules, "qt", _make_fake_qt(include_groupbox=False))

    dlg = real_setup_dialog.RealSetupDialog()
    assert dlg.preflight_expanded is False
    assert dlg.preflight_toggle_button is not None
    assert dlg.preflight_badge_label.visible is False
    assert dlg.save_button.enabled is False

    # Expand via toggle button click
    dlg.preflight_toggle_button.clicked.emit(False)
    assert dlg.preflight_expanded is True
    assert dlg.preflight_badge_label.visible is True

    # Clean DICOM preflight -> PASS, NEVER unlocks save_button or clinic_unlocked!
    v_dcm = dlg.run_dicom_headers_preflight(_make_cbct_headers(5, dz=0.3))
    assert v_dcm.verdict == "PASS"
    assert dlg.save_button.enabled is False
    assert dlg.last_catalog_summary is not None and dlg.last_catalog_summary.clinic_unlocked is False

    # IOS file preflight (.obj with degenerate face) -> WARN preview -> non-destructive apply
    bv, bf = _analytic_box(35.0, 25.0, 18.0)
    deg_f = np.vstack([bf, np.array([[0, 0, 1]], dtype=np.int64)])
    obj_path = tmp_path / "ios_deg.obj"
    write_mesh(obj_path, bv, deg_f, strict=False)
    dlg.preflight_ios_provider = lambda: str(obj_path)
    v_ios = dlg.run_ios_preflight_file()
    assert v_ios is not None and v_ios.verdict == "WARN"
    assert dlg.preflight_apply_repair_button.enabled is True
    assert dlg.apply_ios_repair_preview() is True
    assert dlg.last_repaired_mesh is not None
    assert dlg.last_repaired_mesh[1].shape[0] == 12
    assert dlg.save_button.enabled is False

    # Symlink IOS file -> BLOCK, zero path echo
    if hasattr(os, "symlink"):
        sym_obj = tmp_path / "SECRET_LINK_IOS.obj"
        os.symlink(obj_path, sym_obj)
        v_sym = dlg.run_ios_preflight_file(sym_obj)
        assert v_sym is not None and v_sym.verdict == "BLOCK"
        assert v_sym.reason_code == "SYMLINK_OR_REPARSE_POINT_REJECTED"
        assert "SECRET_LINK_IOS" not in dlg.preflight_summary_label.text

    # Clear preflight resets state cleanly
    dlg.clear_preflight()
    assert dlg.last_repaired_mesh is None
    assert dlg.last_preflight_verdict is not None and dlg.last_preflight_verdict.verdict == "IDLE"
    assert dlg.preflight_apply_repair_button.enabled is False
    assert dlg.save_button.enabled is False


# ---------------------------------------------------------------------------
# 3b. Adversarial pre-audit regressions (PHI closure, fail-open, PythonQt, revert)
# ---------------------------------------------------------------------------
def test_adversarial_zero_echo_fail_closed_and_warning_alignment(
    ui_mods: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mip = ui_mods.mesh_io_panel

    # 1) Unlisted ClinicIntakeError code/message MUST stay closed zero-echo
    secret_exc = cih.ClinicIntakeError(
        "C_SECRET_TOKEN",
        "PatientName=Nguyen^Van^An /" + "Users/Dr Secret/patient_cbct.dcm",
    )
    blk = mip.format_intake_block_verdict(secret_exc, kind="dicom")
    assert blk.verdict == "BLOCK"
    assert blk.reason_code == "INTAKE_ERROR"
    for leak in ("C_SECRET_TOKEN", "Nguyen", "Dr Secret", "patient_cbct.dcm"):
        assert leak not in blk.format_card_text()

    # 2) Unknown verdict string fails closed to BLOCK (never IDLE)
    bogus_v = mip.IntakePreflightVerdict(
        verdict="BOGUS_STATUS",
        kind="ios",
        headline_vi="x",
        metrics_lines=(),
        warnings_vi=(),
        warning_codes=(),
        f06_note_vi="",
    )
    assert "CHẶN (BLOCK)" in bogus_v.format_badge_text()

    # 3) _safe_warning_codes_aligned keeps 1:1 alignment & never drops invalid codes
    aligned, had_unknown = mip._safe_warning_codes_aligned(
        ("PatientName=Alice", "F06_CBCT_GRAYSCALE_UNCALIBRATED", 123)
    )
    assert had_unknown is True
    assert aligned == ("UNKNOWN_WARNING", "F06_CBCT_GRAYSCALE_UNCALIBRATED", "UNKNOWN_WARNING")
    w_lines = mip._format_warning_vi_lines(aligned, ("msg0", "info_msg", "msg2"))
    assert len(w_lines) == 1 and "UNKNOWN_WARNING" in w_lines[0]
    assert "Alice" not in w_lines[0]

    # 4) Anisotropic CBCT warning MUST remain readable (never <PHI đã ẩn> false positive)
    aniso_headers = _make_cbct_headers(6, dz=0.9, spacing=(0.25, 0.25))
    v_aniso, r_aniso = mip.preflight_dicom_headers(aniso_headers)
    assert r_aniso is not None and v_aniso.verdict == "WARN"
    assert "ANISOTROPIC_SPACING_WARNING" in v_aniso.warning_codes
    aniso_txt = v_aniso.format_card_text()
    assert "<PHI đã ẩn>" not in aniso_txt
    assert "bất đẳng hướng" in aniso_txt

    # 5) Tampered CBCT report (hu_calibrated=True or NaN spacing) -> BLOCK
    tampered_cbct = copy.deepcopy(r_aniso)
    object.__setattr__(tampered_cbct, "hu_calibrated", True)
    assert mip.format_cbct_preflight_verdict(tampered_cbct).verdict == "BLOCK"

    tampered_sp = copy.deepcopy(r_aniso)
    object.__setattr__(tampered_sp, "spacing_mm", (float("nan"), 0.3, 0.3))
    assert mip.format_cbct_preflight_verdict(tampered_sp).verdict == "BLOCK"

    # 6) Tampered IOS report (unknown status, empty output, forged PASS with si=None) -> BLOCK/WARN
    bv, bf = _analytic_box(40.0, 30.0, 20.0)
    v_ok, r_ios, _rv, _rf = mip.preflight_ios_mesh_arrays(bv, bf)
    assert v_ok.verdict == "PASS" and r_ios is not None

    bad_status_ios = copy.deepcopy(r_ios)
    object.__setattr__(bad_status_ios, "status", "UNKNOWN")
    bv_bad = mip.format_ios_preflight_verdict(bad_status_ios)
    assert bv_bad.verdict == "BLOCK" and bv_bad.can_apply_repair is False

    empty_ios = copy.deepcopy(r_ios)
    object.__setattr__(empty_ios, "output_faces", 0)
    bv_empty = mip.format_ios_preflight_verdict(empty_ios)
    assert bv_empty.verdict == "BLOCK" and bv_empty.can_apply_repair is False

    forged_pass = copy.deepcopy(r_ios)
    object.__setattr__(forged_pass, "self_intersection_count", None)
    assert mip.format_ios_preflight_verdict(forged_pass).verdict == "WARN"

    # Empty & non-finite IOS arrays -> BLOCK
    assert mip.preflight_ios_mesh_arrays(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))[0].verdict == "BLOCK"
    nan_v = bv.copy()
    nan_v[:, 0] = np.nan
    assert mip.preflight_ios_mesh_arrays(nan_v, bf)[0].verdict == "BLOCK"

    # 7) Corrupt DICOM / missing-IPP DICOM in folder -> WARN (never silently PASS!)
    dcm_dir = tmp_path / "dcm_mixed"
    dcm_dir.mkdir()
    for i in range(4):
        _write_synthetic_dicom_slice(
            dcm_dir / f"slice_{i:02d}.dcm",
            instance_number=i + 1,
            z_mm=i * 0.3,
            sop_uid_suffix=i + 1,
        )
    (dcm_dir / "corrupt_slice.dcm").write_bytes(b"NOT_A_VALID_DICOM_PAYLOAD")
    v_corrupt, _r_c, _h_c = mip.preflight_dicom_folder(dcm_dir)
    assert v_corrupt.verdict == "WARN"
    assert "MALFORMED_DICOM_SKIPPED" in v_corrupt.warning_codes

    # Adversarial PHI injected inside Manufacturer tag -> BLOCK, zero echo
    adv_dir = tmp_path / "dcm_adv_mfr"
    adv_dir.mkdir()
    for i in range(3):
        _write_synthetic_dicom_slice(
            adv_dir / f"slice_{i:02d}.dcm",
            instance_number=i + 1,
            z_mm=i * 0.3,
            sop_uid_suffix=10 + i,
            manufacturer="Nguyen^Van^An",
        )
    v_adv, _r_a, h_a = mip.preflight_dicom_folder(adv_dir)
    assert v_adv.verdict == "BLOCK" and h_a == []
    assert v_adv.reason_code == "PHI_FIELD_REJECTED"
    assert "Nguyen" not in v_adv.format_card_text()

    # Uncollapsed sym/../real_dir symlink bypass rejected on DICOM dir and IOS file
    if hasattr(os, "symlink"):
        real_sub = tmp_path / "real_target_dir"
        real_sub.mkdir()
        obj_file = real_sub / "mesh.obj"
        write_mesh(obj_file, bv, bf, strict=False)
        sym_parent = tmp_path / "sym_parent"
        os.symlink(real_sub, sym_parent)
        traversal_ios = Path(str(sym_parent) + os.sep + ".." + os.sep + "real_target_dir" + os.sep + "mesh.obj")
        with pytest.raises(cih.ClinicIntakeError) as exc_info:
            mip.load_ios_mesh_for_preflight(traversal_ios)
        assert exc_info.value.reason_code == "SYMLINK_OR_REPARSE_POINT_REJECTED"

        traversal_dir = Path(str(sym_parent) + os.sep + ".." + os.sep + "dcm_mixed")
        v_trav, _rt, h_trav = mip.preflight_dicom_folder(traversal_dir)
        assert v_trav.verdict == "BLOCK" and h_trav == []
        assert v_trav.reason_code == "SYMLINK_OR_REPARSE_POINT_REJECTED"

    # Control/bidi char path & unsupported extension & missing-IPP DICOM -> fail closed
    assert mip.preflight_dicom_folder(str(dcm_dir) + "\u202e")[0].reason_code == "UNSAFE_PATH_REJECTED"
    bad_ext = tmp_path / "not_a_mesh.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(cih.ClinicIntakeError) as ext_exc:
        mip.load_ios_mesh_for_preflight(bad_ext)
    assert ext_exc.value.reason_code == "MESH_LOAD_FAILED"

    # Missing IPP slice -> WARN (never silently PASS)
    pydicom = pytest.importorskip("pydicom")
    ipp_dir = tmp_path / "dcm_missing_ipp"
    ipp_dir.mkdir()
    for i in range(4):
        _write_synthetic_dicom_slice(
            ipp_dir / f"s_{i:02d}.dcm",
            instance_number=i + 1,
            z_mm=i * 0.3,
            sop_uid_suffix=20 + i,
        )
    ds_no_ipp = pydicom.dcmread(str(ipp_dir / "s_00.dcm"))
    del ds_no_ipp.ImagePositionPatient
    pydicom.dcmwrite(str(ipp_dir / "scout_no_ipp.dcm"), ds_no_ipp, enforce_file_format=True)
    v_no_ipp, _rn, _hn = mip.preflight_dicom_folder(ipp_dir)
    assert v_no_ipp.verdict == "WARN"
    assert "MISSING_IPP_DICOM_SKIPPED" in v_no_ipp.warning_codes

    # Destroyed PythonQt object & itemData fallback safety
    class _DeadWidget:
        def __getattr__(self, _name: str) -> Any:
            raise RuntimeError("Internal C++ object already deleted")

    dead = _DeadWidget()
    assert mip._qt_call_or_prop(dead, "text", "safe") == "safe"
    assert mip._qt_safe_call(dead, "setText", "x", default="ok") == "ok"
    assert mip._qt_read_checked(dead, True) is True
    assert mip._qt_combo_current_data(dead, "none") == "none"
    mip._qt_set_collapsed(dead, True)
    mip._qt_connect_signal(dead, "clicked", lambda: None)

    itemdata_combo = NS(currentIndex=1, itemData=lambda idx: f"hash_{idx}")
    assert mip._qt_combo_current_data(itemdata_combo) == "hash_1"

    # Slicer-mode apply/revert removes repaired MRML node & restores original selection
    fake_scene_nodes: List[Any] = []
    orig_node = NS(name="Orig")

    class _FakeScene:
        def IsNodePresent(self, n: Any) -> bool:
            return n in fake_scene_nodes

        def RemoveNode(self, n: Any) -> None:
            if n in fake_scene_nodes:
                fake_scene_nodes.remove(n)

    fake_scene_nodes.append(orig_node)
    repaired_node = NS(name="Repaired")

    def _fake_mesh_to_node(_v: Any, _f: Any, name: str = "", save_with_scene: bool = False) -> Any:
        fake_scene_nodes.append(repaired_node)
        return repaired_node

    fake_selector_state = {"cur": orig_node}

    class _FakeSelector:
        def currentNode(self) -> Any:
            return fake_selector_state["cur"]

        def setCurrentNode(self, n: Any) -> None:
            fake_selector_state["cur"] = n

        def blockSignals(self, _f: bool) -> None:
            pass

    monkeypatch.setattr(mip, "qt", None)
    monkeypatch.setattr(mip, "slicer", NS(mrmlScene=_FakeScene()))
    monkeypatch.setattr(mip, "mesh_to_mrml_model_node", _fake_mesh_to_node)

    panel = mip.MeshIOPanel(session=None)
    panel.model_selector = _FakeSelector()
    # Multi-series DICOM combo cleared when switching to IOS preview
    h_a = cih.hash_series_uid("1.2.826.0.1.3680043.8.498.5001")
    h_b = cih.hash_series_uid("1.2.826.0.1.3680043.8.498.5002")
    assert panel.run_dicom_headers_preflight(
        _make_cbct_headers(3, series_uid_hash=h_a) + _make_cbct_headers(3, series_uid_hash=h_b)
    ).verdict == "WARN"
    assert len(panel._preflight_series_candidates) == 2
    assert panel.on_preview_ios_repair_clicked(vertices_lps=bv, faces=bf) is not None
    assert panel._preflight_series_candidates == ()
    assert panel.on_apply_ios_repair_clicked() is True
    assert repaired_node in fake_scene_nodes
    assert fake_selector_state["cur"] is repaired_node
    assert panel.on_revert_ios_repair_clicked() is True
    assert repaired_node not in fake_scene_nodes
    assert fake_selector_state["cur"] is orig_node

    # Stale unapplied IOS preview cleared when switching to DICOM preflight
    assert panel.on_preview_ios_repair_clicked(vertices_lps=bv, faces=bf) is not None
    assert panel._preflight_preview is not None
    assert panel.run_dicom_headers_preflight(_make_cbct_headers(4)).verdict == "PASS"
    assert panel._preflight_preview is None

    panel.dispose()
    panel.set_preflight_expanded(True)
    assert panel.preflight_expanded is False


# ---------------------------------------------------------------------------
# 4. Static hygiene gates (Py3.9 AST, zero bare except, portability, Win strict)
# ---------------------------------------------------------------------------
_OWNED_FILES = (
    REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "mesh_io_panel.py",
    REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "real_setup_dialog.py",
    Path(__file__).resolve(),
)


@pytest.mark.parametrize("path", _OWNED_FILES, ids=lambda p: p.name)
def test_owned_files_py39_ast_and_zero_bare_except(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 9))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
            )
            is_bare_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert node.type is not None, f"Bare except in {path.name}:{node.lineno}"
            assert not (is_broad and is_bare_pass), f"Broad except pass in {path.name}:{node.lineno}"


def test_owned_files_portability_and_windows_readiness_strict() -> None:
    env = {**os.environ, "PYTHONUTF8": "1"}
    targets = [str(p) for p in _OWNED_FILES]
    port_res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_portability.py"), *targets],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert port_res.returncode == 0, port_res.stdout + port_res.stderr

    win_res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_windows_readiness.py"), "--strict", *targets],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert win_res.returncode == 0, win_res.stdout + win_res.stderr
