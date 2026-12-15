"""Read-only S7 multi-site drafts. Worker inputs are in CBCT_LPS, mm, never MRML."""
from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Event
from typing import Sequence

import numpy as np

from ivn import frames, planner, real_setup
from ivn.bridge import BridgeCollisionSettings, BridgeDesign, BridgeSupport
from ivn.catalog import HandpiecePreset, review_catalog
from ivn.crown import CollisionSettings, VirtualCrownSpec, generate_virtual_crown
from ivn.crown_eval import CrownEvalConfig
from ivn.crown_tibase import load_crown_tibase_params
from ivn.fdi_assign import _ARCH_FDI
from ivn.geom.grid import LabelMap
from ivn.guide import DrillKitSpec, LipSpec, SleeveSpec
from ivn.multi_implant import EXACT, ImplantSite, check_common_insertion_path

from .implant_edit import EditPose, _unit


def arch(pathway):
    if pathway == "mandible":
        return _ARCH_FDI[16:]
    if pathway == "maxilla":
        return _ARCH_FDI[:16]
    raise ValueError("Cần chọn đúng một hàm")


def span(pathway, fdis):
    """Keep the first two supports' direction, including pontics across the midline."""
    order = arch(pathway)
    indices = [order.index(fdi) for fdi in fdis]
    if not 2 <= len(indices) <= 6 or len(set(indices)) != len(indices):
        raise ValueError("Cần 2–6 trụ FDI khác nhau trên cùng hàm")
    teeth = order[min(indices):max(indices)+1]
    return teeth if indices[0] < indices[1] else teeth[::-1]


def insertion_frame(points):
    """Independent landmarks: origin, apical direction (+Z), mesiodistal reference (+X)."""
    origin, apical, lateral = np.asarray(points, dtype=float)
    z = _unit(apical - origin)
    y = _unit(np.cross(z, lateral - origin))
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((np.cross(y, z), y, z))
    pose[:3, 3] = origin
    frames.assert_rigid(pose)
    return pose


def anatomy(bundle, ctx):
    """A demo editor intentionally has no masks. Use only the loaded, named segmentations."""
    if bundle.pathway != ctx.pathway:
        raise ValueError("Sai hàm của bộ ảnh")
    lower = bundle.pathway == "mandible"

    def mask(name):
        if not getattr(bundle, "is_real", False):
            return ctx.masks.get(name)
        source = ("mandible" if lower else "maxilla_skull") if name == "bone" else name
        data = bundle.masks.get(source)
        return None if data is None else LabelMap(data, bundle.volume_affine_lps)

    return planner.AnatomyMasks(mask("bone"),
                                mandibular_canal=mask("mandibular_canal") if lower else None,
                                maxillary_sinus=None if lower else mask("maxillary_sinus"))


def local_catalog():
    return real_setup.validate_catalog(real_setup.read_json(real_setup.catalog_path()))


def simulation_catalog():
    """Explicit demo choice only. Same bench objects as scripts/bench_v2_21_multi_implant.py."""
    return dict(
        units="mm", catalog_version="V2-21 simulation",
        items=[dict(ref="sim-I", diameter_mm=4., apex_diameter_mm=3.5, length_mm=10.)],
        components=[dict(component="sleeve", ref="sim-S", inner_diameter_mm=3.,
                         outer_diameter_mm=6., height_mm=4., offset_mm=4.)],
        drill_kit=dict(kit_ref="sim-kit", drill_tip_length_mm=.5, available_drill_lengths_mm=[20, 25],
                       compatible_implant_refs=["sim-I"],
                       handpiece=dict(ref="sim-handpiece", kit_ref="sim-kit", short_mm=18,
                                      long_mm=31, source="V2-21 simulation")),
    )


@dataclass(frozen=True)
class Draft:
    fdi: int
    pose: EditPose
    kit_ref: str
    sleeve_ref: str


def checked_sites(rows, catalog, max_correction):
    kit_data = catalog["drill_kit"]
    kit = DrillKitSpec(**dict(kit_data, handpiece=HandpiecePreset(**kit_data["handpiece"])))
    items = {i["ref"]: i for i in catalog["items"]}
    sleeves = {s["ref"]: s for s in catalog["components"] if s["component"] == "sleeve"}
    components = []
    for row in rows:
        if row.kit_ref != kit.kit_ref or row.pose.catalog_ref not in items or row.sleeve_ref not in sleeves:
            raise ValueError(f"R{row.fdi} không khớp kit, implant hoặc sleeve đã chọn")
        components.extend((
            dict(items[row.pose.catalog_ref], component="implant", catalog_ref=row.pose.catalog_ref,
                 diameter_mm=row.pose.diameter_mm, length_mm=row.pose.length_mm),
            dict(sleeves[row.sleeve_ref], catalog_ref=row.sleeve_ref),
        ))
    saved = dict(schema_version=11, catalog_version=catalog["catalog_version"], units="mm",
                 components=components, kit_ref=kit.kit_ref, handpiece=kit_data["handpiece"])
    review = review_catalog(saved, catalog)
    review.require_match()
    sites = []
    for row, item in zip(rows, review.sleeves):
        sleeve = SleeveSpec(*item.dimensions, lip=LipSpec(*item.lip) if item.lip else None)
        sites.append(ImplantSite(row.fdi, row.pose.to_plan(), sleeve, max_correction))
    return tuple(sites), review, kit


@dataclass(frozen=True)
class WaxUp:
    centers: np.ndarray
    inner_samples: np.ndarray
    gingiva: tuple
    opposing: tuple
    neighbours: tuple
    confirmed: bool

    def prepare(self, frame, teeth, fdis, values):
        if self.confirmed is not True or len(self.centers) != len(teeth):
            raise ValueError("Kiểm tra và xác nhận từng tâm mão theo thứ tự FDI")
        x, y, axis = frame[:3, :3].T
        units = []
        for fdi, center in zip(teeth, self.centers):
            spec = VirtualCrownSpec(fdi, tuple(center), tuple(axis), values["bl"], values["md"],
                                    values["height"], tuple(y))
            if fdi not in fdis:
                units.append(spec)
                continue
            mesh = generate_virtual_crown(spec)
            # Same flat cervical plane as the V2-21 bench. Keep its entire boundary
            # (vertices shared with side faces), not the interior of the cap.
            v, faces = mesh
            cap = np.isclose((v-center) @ axis, spec.height_mm/2, atol=1e-9, rtol=0)
            side_faces = faces[~cap[faces].all(axis=1)]
            rim = v[np.intersect1d(np.flatnonzero(cap), side_faces)]
            units.append(BridgeSupport(fdi, center, mesh, rim, self.confirmed))
        design = BridgeDesign(tuple(units), values["width"], values["link_height"],
                              self.gingiva, self.opposing, self.neighbours)
        # V2-21 sampling parameters. The contact bands never authorize penetration.
        cfg = CrownEvalConfig((0., values["contact"]), (0., values["contact"]), values["region"],
                              values["cluster"], 3, 0., values["margin"], values["wall"], 512)
        tibase = load_crown_tibase_params(gap_mm=values["cement"], min_thickness_mm=values["wall"])
        settings = BridgeCollisionSettings(
            CollisionSettings(-axis, self.inner_samples, cfg, mesiodistal_lps=x),
            replace(tibase, spacing_mm=values["spacing"]),
            values["gingival"], values["occlusal"], values["proximal"])
        settings.validate()
        return design, settings


class _Cancellable(Sequence):
    """Check between sites, supports and collision contexts in the unmodified V2-21 loops."""

    def __init__(self, items, cancel):
        self.items = items
        self.cancel = cancel

    def __len__(self):
        return len(self.items)

    def __getitem__(self, key):
        if self.cancel.is_set():
            raise CancelledError()
        return self.items[key]


@dataclass(frozen=True)
class AssessmentRequest:
    pathway: str
    rows: tuple[Draft, ...]
    catalog: dict
    frame: np.ndarray
    volume: planner.Volume
    masks: planner.AnatomyMasks
    values: dict
    wax_up: WaxUp | None = None

    def evaluate(self, cancel):
        if cancel.is_set():
            raise CancelledError()
        frames.assert_rigid(self.frame)
        fdis = tuple(r.fdi for r in self.rows)
        teeth = span(self.pathway, fdis)
        v = self.values
        limits = planner.MultiImplantLimits("S7 · " + self.catalog["catalog_version"], v["surface"],
                                            v["angle"], v["sleeve"], v["canal"], v["sinus"],
                                            v["bone"], v["budget"])
        sites, review, kit = checked_sites(self.rows, self.catalog, v["correction"])
        sites = _Cancellable(sites, cancel)
        args = dict(catalog_review=review, kit=kit, insertion_pose_lps=self.frame)
        if self.wax_up is None:
            # The combined API requires confirmed supports. For the implants-only
            # button run its same two measurements, with no placeholder bridge.
            path = check_common_insertion_path(sites, **args, min_surface_distance_mm=limits.min_surface_distance_mm,
                                               max_axis_angle_deg=limits.max_axis_angle_deg,
                                               min_sleeve_gap_mm=limits.min_sleeve_gap_mm)
            if cancel.is_set():
                raise CancelledError()
            distances = planner._site_clearances(sites, path.jaw, review, self.volume, self.masks, limits)
            result = planner.MultiImplantAssessment(path, tuple(distances), None)
        else:
            design, settings = self.wax_up.prepare(self.frame, teeth, fdis, v)
            design = replace(design, units=_Cancellable(design.units, cancel),
                             adjacent_meshes=_Cancellable(design.adjacent_meshes, cancel))
            result = planner.evaluate_multi_implant_plan(
                sites, **args, volume=self.volume, masks=self.masks, limits=limits,
                bridge_design=design, collision_settings=settings)
        if cancel.is_set():
            raise CancelledError()
        return result


# An EDT already in native code can outlive its panel. Keep the single worker
# across panel lifetimes so reopening never overlaps it or waits on the Qt thread.
_ASSESSMENTS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="multi-implant")


class MultiImplantStep:
    """Owner-thread state. Each submission has its own cancellation event."""

    def __init__(self):
        self._disposed = False
        self._cancel = Event()
        self.future = None
        self.result = None

    def invalidate(self):
        self._cancel.set()
        if self.future is not None:
            self.future.cancel()
        self.future = self.result = None

    def start(self, request):
        if self._disposed:
            raise RuntimeError("Ngăn đa trụ đã đóng")
        self.invalidate()
        self._cancel = Event()
        self.future = _ASSESSMENTS.submit(request.evaluate, self._cancel)

    def collect(self):
        job = self.future
        if job is None or not job.done():
            return None
        self.future = None
        if not self._cancel.is_set():
            self.result = job.result()
        return self.result

    def dispose(self):
        self._disposed = True
        self.invalidate()


def describe(result):
    def mm(value):
        return "UNKNOWN" if value is None else f"{value:.3f} mm"

    def gap(measurement, distance):
        if measurement.overlap:
            return f"{mm(distance)} · VA CHẠM (độ xuyên {mm(measurement.penetration_depth_mm)})"
        return ("" if measurement.exactness == EXACT else "cận dưới ") + mm(distance)

    path = result.path
    lines = ["ESTIMATED · " + ("BLOCKED" if result.blocked else "Cần bác sĩ kiểm tra")]
    for pair in path.pairs:
        p = pair.implant
        lines.append(f"R{p.id_a}–R{p.id_b} · nền {mm(pair.platform_distance_mm)} · "
                     f"trục {mm(pair.center_distance_mm)} · mép {gap(p, p.surface_distance_mm)} · "
                     f"phân kỳ {p.axis_angle_deg:.2f}° · sleeve {gap(pair.sleeve, pair.sleeve.distance_mm)}")
    for c, angle in zip(result.clearances, path.deviations_deg):
        lines.append(f"R{c.site_fdi} · lệch hướng lắp {angle:.2f}° · xương {mm(c.bone_wall_mm)} · "
                     f"ống {mm(c.canal_mm)} · xoang {mm(c.sinus_mm)} " + ", ".join(c.violations))
    lines.extend(path.violations)
    b = result.bridge
    if b is None:
        lines.append("Chưa có cầu kiểm tra va chạm.")
    else:
        lines.append(f"Cầu · {b.n_components} mảnh · Euler {b.euler_characteristic} · "
                     f"nướu {mm(b.gingival_gap_mm)} · đối {mm(b.occlusal_gap_mm)}")
        lines.extend(f"R{c.sites[0]}–R{c.sites[1]} · {c.area_mm2:.2f} mm²" for c in b.connectors)
    return "\n".join(lines)
