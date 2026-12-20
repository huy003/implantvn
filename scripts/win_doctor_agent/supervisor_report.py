"""Offline supervisor dossier for a single local phantom run. Run with the project venv."""
from __future__ import annotations

from collections import Counter
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ivn.phi_f06_guard import validate_clean_nested_payload
from scripts import benchmark_vs_bsr as benchmark
from scripts import bsr_windows_capture as capture
from scripts.win_doctor_agent import APPS, ERRORS, PROTOCOL, STEPS, TOKEN_ENV, TOOLS, BridgeError, Parser
from scripts.win_doctor_agent.doctor_agent_mcp import check_isolation

DOSSIER = "SUPERVISOR_COMPARISON_DOSSIER_VI.md"


def _require(condition):
    if not condition:
        raise ValueError("INVALID_OUTPUT")


def _json(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=capture._unique)


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _nullable(predicate):
    return lambda v: v is None or predicate(v)


def _utc(value):
    # The shared PHI guard also checks the actual calendar and UTC offset.
    return type(value) is str and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)", value)


def _validate(value, schema):
    """Dictionaries are exact, lists homogeneous, sets are string enums."""
    if isinstance(schema, dict):
        _require(type(value) is dict and value.keys() == schema.keys())
        for key, spec in schema.items():
            _validate(value[key], spec)
    elif isinstance(schema, list):
        _require(type(value) is list)
        for item in value:
            _validate(item, schema[0])
    elif isinstance(schema, (set, frozenset)):
        _require(type(value) is str and value in schema)
    elif isinstance(schema, type):
        _require(type(value) is schema)
    elif callable(schema):
        _require(schema(value))
    else:
        _require(type(value) is type(schema) and value == schema)


def _fields(names, spec):
    return dict.fromkeys(names.split(), spec)


_ASSISTANCE = set(PROTOCOL["assistance"])
_TRACE = dict(seq=int, ts_utc=_utc, app=_nullable(lambda v: type(v) is str and v in APPS),
              step=_nullable(lambda v: type(v) is str and v in STEPS),
              tool=_nullable(lambda v: type(v) is str and v in TOOLS), ok=bool,
              error_code=_nullable(lambda v: type(v) is str and v in ERRORS),
              latency_ms=lambda v: _number(v) and v >= 0,
              element_count=_nullable(lambda v: type(v) is int and 0 <= v <= 80),
              screen_changed=_nullable(lambda v: type(v) is bool), assistance=_ASSISTANCE)


def _trace(out):
    rows = []
    for seq, line in enumerate(capture._read(out / "session_trace.jsonl").splitlines(), 1):
        row = _json(line)
        _validate(row, _TRACE)
        validate_clean_nested_payload(row)
        _require(row["seq"] == seq and row["ok"] == (row["error_code"] is None))
        _require(row["tool"] is not None or not row["ok"])
        rows.append(row)
    _require(rows)
    return rows


def _log(out, file, event):
    rows = _json(capture._read(out / file))
    _validate(rows, [dict(app=set(APPS), step=set(STEPS), detail=set(PROTOCOL[event]), assistance=_ASSISTANCE)])
    validate_clean_nested_payload(rows)
    return rows


def _times(out, file, columns):
    rows = csv.reader(io.StringIO(capture._read(out / file).decode("utf-8-sig")), strict=True)
    _require(next(rows, None) == columns)
    result = {}
    for row in rows:
        _require(len(row) == len(columns) and row[0] in STEPS and row[0] not in result)
        if "notes" in columns and row[-1]:
            capture._token(row[-1])  # Validate locally, discard before aggregation.
        values = []
        for v in row[1:3]:
            _require(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", v))
            values.append(capture._seconds(v))
        result[row[0]] = values
    _require(result)
    return result


# Closed subset emitted by capture.finalize --run-benchmark (no physical-fit log).
_METRIC = _nullable(_number)
_BOOL = _nullable(lambda v: type(v) is bool)
_INT = _nullable(lambda v: type(v) is int)


def _vector(v):
    return type(v) is list and len(v) == 3 and all(_number(x) for x in v)


_COORDS = dict(coordinate_frame="CBCT_LPS", units="mm")
_SITE = dict(fdi=int, diameter_match=_BOOL, length_match=_BOOL,
             length_match_basis={"catalog_nominal", "derived_endpoint_span", "missing_nominal_on_one_side"},
             dibix_converted_from_ras=bool, bsr_converted_from_ras=bool,
             **_fields("entry_deviation_mm entry_lateral_deviation_mm apex_deviation_mm angular_deviation_deg "
                       "depth_delta_mm abs_depth_delta_mm dibix_geometric_length_mm bsr_geometric_length_mm "
                       "geometric_length_delta_mm", _number),
             **_fields("dibix_diameter_mm bsr_diameter_mm diameter_delta_mm dibix_length_mm bsr_length_mm "
                       "length_delta_mm dibix_catalog_length_mm bsr_catalog_length_mm", _METRIC))
_POSE = dict(**_COORDS, dimension_match_tolerance_mm=_number, matched_fdi_sites=[int], sites=[_SITE],
             unmatched_dibix_fdi_sites=[int], unmatched_bsr_fdi_sites=[int], all_sites_matched=bool,
             n_matched_sites=int, summary=dict(all_dimensions_matched=_BOOL, **_fields(
                 "max_entry_deviation_mm mean_entry_deviation_mm max_apex_deviation_mm mean_apex_deviation_mm "
                 "max_angular_deviation_deg mean_angular_deviation_deg max_abs_depth_delta_mm", _METRIC)))
_MESH = dict(**_fields("n_vertices n_faces degenerate_faces non_manifold_edges non_manifold_vertices "
                       "n_boundary_edges n_components euler_characteristic", int),
             **_fields("is_watertight is_closed_manifold is_oriented units_verified_mm geometry_manifold_ok "
                       "strict_cad_ok", bool), positive_signed_volume=_BOOL, genus=_INT, self_intersections=_INT,
             surface_area_mm2=_number, signed_volume_mm3=_METRIC, bbox_mm=_fields("min max size", _vector),
             units_mm_status={"mm", "WARNING_OUT_OF_ARCH_RANGE"},
             orientation_status={"POSITIVE_OUTWARD", "OPEN_UNVERIFIED", "INCONSISTENT", "INVERTED_NEGATIVE_VOLUME",
                                 "OPEN_WITH_INVERTED_CLOSED_COMPONENT", "NESTED_OR_UNDETERMINED",
                                 "MIXED_COMPONENT_ORIENTATION"})
_DIRECTION = _fields("mean_mm rms_mm p95_mm p99_mm max_mm", _number)
_BOUNDS = _fields("hausdorff_sampling_error_bound_mm hausdorff_exact_upper_bound_mm", _METRIC)
_SLEEVE = dict(sleeve_id=str, fdi=_INT, status={"MEASURED", "UNVERIFIABLE"},
               **_fields("dibix_radius_mm bsr_radius_mm radius_delta_mm diameter_delta_mm axis_angle_deg "
                         "center_lateral_delta_mm dibix_fit_rms_mm bsr_fit_rms_mm", _METRIC))
_GUIDE = dict(**_COORDS, evidence_tier="ESTIMATED", dibix_mesh=_MESH, bsr_mesh=_MESH,
              face_count_delta=int, bbox_size_delta_mm=_vector, signed_volume_delta_mm3=_METRIC,
              symmetric_surface_distance_mm=dict(evidence_tier="ESTIMATED", hausdorff_is_sampled_lower_bound=True,
                  **_BOUNDS, **_fields("rms_mm mean_mm p95_mm p99_mm hausdorff_max_mm", _number)),
              dibix_to_bsr_distance_mm=_DIRECTION, bsr_to_dibix_distance_mm=_DIRECTION,
              sampling_disclosure=dict(evidence_tier="ESTIMATED", method={"exact_aabb_bvh_dense_barycentric_surface",
                  "cKDTree_vertices_only"}, disclosure=str, **_BOUNDS,
                  **_fields("target_sample_spacing_mm dibix_effective_spacing_mm bsr_effective_spacing_mm "
                            "dibix_actual_max_subedge_mm bsr_actual_max_subedge_mm", _METRIC),
                  **_fields("subdivision_cap dibix_query_samples bsr_query_samples dibix_kdtree_points "
                            "bsr_kdtree_points", int), dibix_subdivision_capped=bool, bsr_subdivision_capped=bool),
              sleeve_bore_comparisons=lambda v: v is None or _validate(v, [_SLEEVE]) is None)
_TIMING = dict(units="seconds", ratio_definition="bsr_seconds_divided_by_dibix_seconds", n_steps=int,
               steps=[dict(step=set(STEPS), **_fields("dibix_seconds bsr_seconds delta_seconds speedup_ratio ratio",
                           _number), outcome={"SLOWER", "FASTER", "EQUAL"}, is_slowdown=bool)],
               **_fields("total_dibix_seconds total_bsr_seconds total_delta_seconds overall_speedup_ratio", _number),
               slower_steps=[set(STEPS)], faster_steps=[set(STEPS)], n_slower_steps=int, n_faster_steps=int)
_PAIR = dict(pairing_status={"INDEPENDENTLY_VERIFIED", "UNAVAILABLE", "OPERATOR_ATTESTED"},
             pairing_attestation={"none", "operator_attested"},
             pairing_detail={"cbct_and_ios_digests_matched", "cbct_volume_matched_ios_attested",
                             "operator_attested_without_full_source_digests", "cbct_volume_matched_ios_digest_missing",
                             "ios_digest_matched_cbct_volume_missing", "no_plan_source_identity_available"},
             **_fields("cbct_volume_pairing ios_source_pairing dataset_id_pairing",
                       {"MATCH", "MISSING_BOTH", "MISSING_ONE_SIDE"}),
             source_hashes=_fields("dibix_volume_sha256 bsr_volume_sha256 dibix_ios_sha256 bsr_ios_sha256",
                                   _nullable(lambda v: type(v) is str)),
             plan_file_digests_identical=bool, stl_file_digests_identical=bool)
_SECTIONS = {"implant_pose_comparison", "guide_mesh_comparison", "timing_comparison"}
_REPORT = dict(schema=benchmark.BENCHMARK_SCHEMA_ID, disclaimer=str, research_notice=benchmark.RESEARCH_ONLY_NOTICE,
               evidence_tier="ESTIMATED", **_COORDS, generated_utc=_utc, case_label=str, dataset_pairing=_PAIR,
               evidence_classification=dict(is_synthetic=bool, completed_sections=[_SECTIONS],
                    missing_dod11_sections=[_SECTIONS], dod11_complete=bool, dod12_present=False,
                    evidence_status={"SYNTHETIC_HARNESS_RUN", "INCOMPLETE_DOD11_UNPAIRED", "INCOMPLETE_DOD11",
                                     "DOD11_MEASURED_PAIRED", "DOD11_MEASURED_OPERATOR_ATTESTED"}),
               inputs={k: dict(role=k, sha256=str, size_bytes=int) for k in (*capture.ROLES, "timings")},
               implant_pose_comparison=_POSE, guide_mesh_comparison=_GUIDE,
               timing_comparison=_TIMING, physical_fit_verification=None)


def _metrics(out, timings):
    path = capture._checked(out / "benchmark_report.json")
    if not path.exists():
        return {}
    report = _json(capture._read(path))
    # No textual data (including an optional note) is ever formatted into Markdown.
    benchmark.assert_zero_phi_and_paths(report)
    if "notes" in report:
        _require(type(report.pop("notes")) is str)
    _validate(report, _REPORT)
    capture._token(report["case_label"])
    steps = report["timing_comparison"]["steps"]
    _require(len(steps) == len(timings) and {
        s["step"]: [s["dibix_seconds"], s["bsr_seconds"]] for s in steps} == timings)
    summary = report["implant_pose_comparison"]["summary"]
    distances = report["guide_mesh_comparison"]["symmetric_surface_distance_mm"]
    return {key: source[key] for source, keys in (
        (summary, ("max_entry_deviation_mm", "max_apex_deviation_mm", "max_angular_deviation_deg")),
        (distances, ("rms_mm", "p95_mm", "hausdorff_max_mm"))) for key in keys if source[key] is not None}


def _percentile(sorted_values, p):
    return sorted_values[math.ceil(len(sorted_values)*p)-1] if sorted_values else "NA"


def build(out_dir):
    out = capture._output(Path(out_dir))
    trace = _trace(out)
    paired = _times(out, "timings.csv", ["step", "dibix_seconds", "bsr_seconds", "notes"])
    dibix = _times(out, "dibix.csv", ["step", "dibix_seconds"])
    _require(dibix == {step: [values[0]] for step, values in paired.items()})
    inventory = _log(out, "ui_inventory.json", "inventory")
    friction = _log(out, "doctor_friction_log.json", "friction")
    metrics = _metrics(out, paired)
    lines = ["# Đối chiếu DIBIX và BSR", "", "## Thao tác và thời gian", "",
             "| Bước | Ứng dụng | Giây | Nhấp | p50 ms | p95 ms | Thử lại | Nhường | Hỗ trợ |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    gaps = ["", "## Đối chiếu chức năng và việc cần xử lý", "",
            "| Bước | Ứng dụng | present | missing | uncertain | P0 | P1 | P2 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for step in STEPS:
        for index, app in enumerate(("dibix", "bsr")):
            def matches(row):
                return row["step"] == step and row["app"] == app

            calls = list(filter(matches, trace))
            latency = sorted(r["latency_ms"] for r in calls)
            clicks = sum(r["ok"] and r["tool"] in ("click_element", "click_xy") for r in calls)
            retries = sum(not a["ok"] and a["tool"] is not None and a["tool"] == b["tool"]
                          for a, b in zip(calls, calls[1:]))
            yields = sum(r["error_code"] in {"DESKTOP_LOCKED", "MODAL_OR_OCCLUDED_WINDOW", "AUTH_SURFACE_BLOCKED",
                         "STUCK_OR_PRECISION_PICK", "UIA_TIMEOUT", "BRIDGE_ERROR"} or
                         (r["tool"] == "yield_to_user" and r["error_code"] == "YIELDED") for r in calls)
            seconds = paired.get(step, ["NA", "NA"])[index]
            mode = "human_assisted" if any(r["assistance"] == "human_assisted" for r in calls) else (
                "agent_driven" if calls else "NA")
            lines.append(f"| {step} | {app} | {seconds} | {clicks} | {_percentile(latency, .5)} | "
                         f"{_percentile(latency, .95)} | {retries} | {yields} | {mode} |")
            features = Counter(r["detail"] for r in filter(matches, inventory))
            backlog = Counter(r["detail"] for r in filter(matches, friction))
            gaps.append(f"| {step} | {app} | {features['present']} | {features['missing']} | "
                        f"{features['uncertain']} | {backlog['P0']} | {backlog['P1']} | {backlog['P2']} |")
    lines.extend(gaps)
    if metrics:
        lines.extend(["", "## ESTIMATED", "", "| Chỉ số | Giá trị |", "|---|---:|"])
        lines.extend(f"| {key} | {number} |" for key, number in metrics.items())
    capture._write(capture._checked(out / DOSSIER), ("\n".join(lines) + "\n").encode("utf-8"))


def main(argv=None):
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        check_isolation()
        if TOKEN_ENV in os.environ:
            raise BridgeError("POLICY_DENIED")
        build(args.out_dir)
    except BridgeError:
        print("POLICY_DENIED", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError, csv.Error):
        print("INVALID_OUTPUT", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
