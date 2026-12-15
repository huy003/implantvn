# -*- coding: utf-8 -*-
"""V2-48: kiem chung xuat XNav/Navident NGHIEN CUU (frame, SE(3), image_position, khu hoi) tren 2 ca that.

Chay duoc bang PythonSlicer (Python 3.9) va bang Slicer 5.8.1 headless (them buoc doi chieu MRML IJK->RAS):

    LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR=<dir co real_lower/ real_upper/> \\
        PYTHONPATH=<repo> PythonSlicer scripts/slicer_nav_export_check.py --repo <repo>
    LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR=<dir> Slicer --no-splash --no-main-window \\
        --python-script scripts/slicer_nav_export_check.py --repo <repo>

Voi moi ca (real_lower, real_upper): nap bundle that (kiem sha256), dung pose trong FOV cua bundle (KHONG phai pose bac si dat:
ca that chua co chuoi duyet day du tren may nay), xuat goi nghien cuu, doc lai tu dia, tai tao platform/apex/truc tu goi
XNav (70 truong descriptor + marker GPI) va Navident, so voi toa do LPS dau vao: sai so <= 1e-6 mm, <= 1e-6 deg; ReviewGraph khong doi.
Moi dau ra RESEARCH ONLY / ESTIMATED (chua hieu chuan thiet bi dich). ASCII-only. Khong ghi du lieu benh nhan ra repo.
"""
import copy
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

TOL_MM = 1e-6
TOL_DEG = 1e-6
KEYS = ("real_lower", "real_upper")
IP_ANISO = (12.5, -340.25, 77.125)


def _arg(name):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


def log(msg):
    print("[NAV] " + msg)
    sys.stdout.flush()


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _string(key, value):
    raw = value if isinstance(value, bytes) else value.encode("ascii")
    return bytes([key, len(raw)]) + raw


def descriptor_bytes(plan_message):
    """DescriptorProto tong hop, doc lap voi cac ham pb_* cua ivn (ten truong ngoai pham vi kiem la gia)."""
    if plan_message:
        name, numbers = "PlanPB", list(range(1, 21)) + list(range(22, 27)) + list(range(28, 50))
        specs = {5: ("implants", 3, 11, ".xnav.ImplantPB"), 9: ("fiducialData", 3, 11, ".xnav.FiducialsDataPB"),
                 12: ("protoVersion", 2, 17, ""), 49: ("activeQuadStripMaxilla", 1, 9, "")}
    else:
        name, numbers = "ImplantPB", list(range(1, 24))
        specs = {1: ("identifier", 1, 17, ""), 2: ("transform", 1, 11, ".xnav.RowMajorMatrixPB"), 3: ("length", 1, 1, ""),
                 4: ("apicalDiam", 1, 1, ""), 5: ("occlusalDiam", 1, 1, "")}
    data = _string(10, name)
    for n in numbers:
        label, card, kind, ref = specs.get(n, ("example%d" % n, 1, 9, ""))
        field = _string(10, label) + bytes([24, n, 32, card, 40, kind]) + (_string(50, ref) if ref else b"")
        data += _string(18, field)
    return data


def review_digest(graph):
    return json.dumps({"a": {k: [v.version, v.state, list(v.depends_on)] for k, v in sorted(graph.a.items())},
                       "log": [(e["artifact"], e["from"], e["to"], e["by"], e["note"]) for e in graph.log]}, sort_keys=True)


def make_graph():
    from ivn.review import Artifact, ReviewGraph
    g = ReviewGraph()
    g.add(Artifact("plan", "implant_plan"))
    g.add(Artifact("report", "report", depends_on=["plan"]))
    g.transition("plan", "under_review", by="BAC-SI-TAI-MAY")
    g.transition("plan", "approved", by="BAC-SI-TAI-MAY")
    return g


def corner_err(a, b, shape_kji):
    import numpy as np
    k, j, i = [s - 1 for s in shape_kji]
    pts = np.array([[x, y, z, 1.0] for x in (0, i) for y in (0, j) for z in (0, k)]).T
    return float(np.max(np.linalg.norm((a @ pts - b @ pts)[:3], axis=0)))


def poses_for(aff, shape_kji):
    """3 pose trong FOV cua bundle: doc theo truc k, xien 15 do quanh truc i, va truc ~ LPS-y (nhanh y_hint khac)."""
    import numpy as np
    k, j, i = shape_kji
    ctr = (aff @ np.array([(i - 1) / 2.0, (j - 1) / 2.0, (k - 1) / 2.0, 1.0]))[:3]
    ui, uk = aff[:3, 0] / np.linalg.norm(aff[:3, 0]), aff[:3, 2] / np.linalg.norm(aff[:3, 2])
    th = np.radians(15.0)
    oblique = np.cos(th) * uk + np.sin(th) * np.cross(ui, uk) + 0.1 * ui
    off = (aff @ np.array([0.4 * i, 0.5 * j, 0.5 * k, 1.0]))[:3]
    return [("axial_k", tuple(ctr), tuple(uk), 11.5), ("oblique15", tuple(off), tuple(oblique / np.linalg.norm(oblique)), 10.0),
            ("axis_lps_y", tuple(ctr), (0.0, 0.95, 0.31225), 13.0)]


def preset_with(repo, tmp, name, value):
    p = json.loads((repo / "config" / "presets" / "nav_export_research.json").read_text(encoding="utf-8"))
    p["values"]["xnav.image_position_mm"]["value"] = list(value)
    f = tmp / name
    f.write_text(json.dumps(p), encoding="utf-8")
    return f


def run_case(key, bundle, repo, mode):
    import numpy as np
    from ivn import nav_export as N
    from ivn import xnav_case_export as X

    aff = np.asarray(bundle.volume_affine_lps, float)
    shape = bundle.volume_data.shape
    geom = N.dicom_geometry_from_affine(aff)
    back = N.affine_from_dicom_geometry(geom)
    ge = corner_err(aff, back, shape)
    check(ge <= TOL_MM, "%s: DICOM geometry roundtrip %.3e mm" % (key, ge))
    log("%s: shape_kji=%s spacing_ijk=%s IPP=%s normal_dev=%.2e dicom_corner_roundtrip=%.2e mm" % (
        key, tuple(shape), [round(s, 6) for s in geom["spacing_ijk_mm"]], [round(v, 3) for v in geom["image_position_patient_mm"]],
        geom["normal_deviation"], ge))
    tmp = Path(tempfile.mkdtemp(prefix="ivn_nav_%s_" % key))
    ipp = tuple(geom["image_position_patient_mm"])
    jobs = []
    for idx, (pname, plat, axis, length) in enumerate(poses_for(aff, shape)):
        for ip in ((0.0, 0.0, 0.0), IP_ANISO, ipp) if idx == 0 else (IP_ANISO,):
            jobs.append((pname, plat, axis, length, ip))
    worst = {"platform_mm": 0.0, "apex_mm": 0.0, "axis_deg": 0.0, "navident_platform_mm": 0.0, "navident_apex_mm": 0.0,
             "navident_axis_deg": 0.0}
    last_dir = None
    for n, (pname, plat, axis, length, ip) in enumerate(jobs):
        out = tmp / ("pkg%d" % n)
        files = X.export_xnav_research(
            out, case_id=bundle.case_id, site_fdi=46, volume=bundle.volume_data, implant_id="synthetic-pose",
            platform_lps=plat, axis_lps=axis, diameter_mm=4.1, length_mm=length, catalog_ref=None, image_affine_lps=aff,
            preset_path=preset_with(repo, tmp, "preset%d.json" % n, ip))
        rep = X.verify_xnav_research_package(out)
        for k in worst:
            worst[k] = max(worst[k], rep[k])
        xj = json.loads(files[X.XNAV_JSON_NAME].read_text(encoding="utf-8"))
        check(xj["approval"] == "not_approved" and xj["frame_status"] == "ESTIMATED" and "RESEARCH ONLY" in xj["label"],
              "%s/%s: thieu nhan RESEARCH ONLY/ESTIMATED" % (key, pname))
        check("RESEARCH ONLY" in xj["navident_research"]["label"] and xj["navident_research"]["calibration"] is None,
              "%s/%s: Navident thieu nhan" % (key, pname))
        check(tuple(xj["image_position_mm"]) == tuple(ip), "image_position ghi sai")
        log("%s/%s ip=%s: inside_fov=%s platform=%.2e mm apex=%.2e mm axis=%.2e deg | navident platform=%.2e apex=%.2e axis=%.2e" % (
            key, pname, [round(v, 3) for v in ip], xj["image_geometry"]["implant_ends_inside_volume"], rep["platform_mm"],
            rep["apex_mm"], rep["axis_deg"], rep["navident_platform_mm"], rep["navident_apex_mm"], rep["navident_axis_deg"]))
        last_dir = out
    for k in ("platform_mm", "apex_mm", "navident_platform_mm", "navident_apex_mm"):
        check(worst[k] <= TOL_MM, "%s: %s = %.3e > 1e-6 mm" % (key, k, worst[k]))
    for k in ("axis_deg", "navident_axis_deg"):
        check(worst[k] <= TOL_DEG, "%s: %s = %.3e > 1e-6 deg" % (key, k, worst[k]))
    log("%s: %d goi, sai so lon nhat: %s" % (key, len(jobs), {k: "%.2e" % v for k, v in worst.items()}))

    return worst, last_dir, tmp, geom


def random_rigid(rng):
    import numpy as np
    v = rng.normal(size=3)
    v /= np.linalg.norm(v)
    th = rng.uniform(0.2, 3.0)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
    return R, rng.uniform(-200, 200, 3)


def gpi_check(key, pkg_dir):
    import numpy as np
    from ivn import nav_export as N
    from ivn import xnav_case_export as X
    plan = N.read_nav_plan(pkg_dir / X.NAV_PLAN_NAME)
    rng = np.random.default_rng(48)
    pts = np.array([[1., 3., 2.], [8., 0., 4.], [2., 5., 9.], [3., 0., 0.]]) * 7.0
    ids = ["m1", "m2", "m3", "m4"]
    worst = 0.0
    for _ in range(10):
        R, t = random_rigid(rng)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = R, t
        frame = {"source": "CBCT_LPS", "target": "GPI_MARKER", "unit": "mm", "matrix_4x4": m.tolist(), "marker_ids": ids}
        markers = [{"id": k, "lps_mm": p.tolist(), "gpi_mm": (R @ p + t).tolist()} for k, p in zip(ids, pts)]
        text = N.gpi_dumps(plan, frame=frame, markers=markers)
        d = json.loads(text)
        check(d["status"] == "ESTIMATED" and "RESEARCH ONLY" in d["label"] and d["calibration"] is None, "GPI thieu nhan")
        worst = max(worst, N.gpi_roundtrip_error_mm(text, plan=plan))
    for bad_R, why in ((np.diag([1.0, 1.0, -1.0]), "det=-1"), (1.1 * np.eye(3), "scale=1.1")):
        frame = {"source": "CBCT_LPS", "target": "GPI_MARKER", "unit": "mm", "marker_ids": ids,
                 "matrix_4x4": np.vstack([np.hstack([bad_R, np.zeros((3, 1))]), [0, 0, 0, 1]]).tolist()}
        markers = [{"id": k, "lps_mm": p.tolist(), "gpi_mm": (bad_R @ p).tolist()} for k, p in zip(ids, pts)]
        try:
            N.gpi_dumps(plan, frame=frame, markers=markers)
        except N.NavExportError:
            continue
        raise AssertionError("GPI frame %s khong bi tu choi" % why)
    check(worst <= TOL_MM, "GPI roundtrip %.3e mm" % worst)
    log("%s: GPI 4 marker x 10 frame ngau nhien: roundtrip max %.2e mm; det=-1 va scale=1.1 bi tu choi" % (key, worst))
    return worst


def descriptor_check():
    from ivn import nav_export as N
    iname, ifields = N.read_xnav_descriptor(descriptor_bytes(False))
    pname, pfields = N.read_xnav_descriptor(descriptor_bytes(True))
    check((iname, len(ifields), pname, len(pfields)) == ("ImplantPB", 23, "PlanPB", 47), "descriptor khong du truong")
    total = len(ifields) + len(pfields)
    check(total == 70, "so truong descriptor %d != 70" % total)
    log("descriptor: ImplantPB=%d + PlanPB=%d = %d truong (khop R-13-02)" % (len(ifields), len(pfields), total))
    return total


def negatives(key, bundle, tmp, repo):
    import numpy as np
    from ivn import nav_export as N
    from ivn import xnav_case_export as X
    aff = np.asarray(bundle.volume_affine_lps, float)
    _n, plat, axis, length = poses_for(aff, bundle.volume_data.shape)[0]
    small = np.zeros((2, 2, 2), np.int16)

    def export(dest, affine=aff, preset=None, platform=plat, ax=axis):
        return X.export_xnav_research(dest, case_id="neg", site_fdi=46, volume=small, implant_id="neg", platform_lps=platform,
                                      axis_lps=ax, diameter_mm=4.0, length_mm=length, image_affine_lps=affine, preset_path=preset)
    flip = aff @ np.diag([1.0, 1.0, -1.0, 1.0])
    nan_aff = aff.copy()
    nan_aff[0, 3] = np.nan
    zero_aff = aff.copy()
    zero_aff[:3, 1] = 0.0
    shear = aff.copy()
    shear[:3, 0] += 1e-2 * aff[:3, 1]
    cases = [("affine det<0", dict(affine=flip)), ("affine NaN", dict(affine=nan_aff)), ("affine suy bien", dict(affine=zero_aff)),
             ("affine shear/gantry", dict(affine=shear)), ("affine 3x3", dict(affine=aff[:3, :3])),
             ("preset image_position NaN", dict(preset=preset_with(repo, tmp, "nan.json", (float("nan"), 0.0, 0.0)))),
             ("preset image_position 1e9", dict(preset=preset_with(repo, tmp, "huge.json", (1e9, 0.0, 0.0)))),
             ("preset thieu", dict(preset=tmp / "no_such_preset.json")),
             ("truc 0", dict(ax=(0.0, 0.0, 0.0))), ("platform NaN", dict(platform=(float("nan"), 0.0, 0.0)))]
    for n, (why, kw) in enumerate(cases):
        dest = tmp / ("neg%d" % n)
        try:
            export(dest, **kw)
        except N.NavExportError:
            check(not dest.exists(), "%s: bi tu choi nhung van tao thu muc" % why)
            continue
        raise AssertionError("%s: khong bi tu choi (fail-open)" % why)
    # SE(3) truc tiep
    M = N.bsp_matrix((1.0, 2.0, 3.0), (0, 1, 0), (0, 0, 1), (0, 0, 0))
    for why, mut in (("det=-1", lambda m: m.__setitem__((slice(0, 3), 0), -m[:3, 0])), ("scale=1.1", lambda m: m.__setitem__((slice(0, 3), slice(0, 3)), 1.1 * m[:3, :3])),
                     ("NaN", lambda m: m.__setitem__((0, 3), float("nan"))), ("suy bien", lambda m: m.__setitem__((slice(0, 3), 1), 0.0))):
        m = M.copy()
        mut(m)
        try:
            N.validate_se3(m, why)
        except N.NavExportError:
            continue
        raise AssertionError("validate_se3 chap nhan %s" % why)
    for bad in (None, (float("nan"), 0, 0), (0, float("inf"), 0), (1, 2), (1e9, 0, 0)):
        try:
            N.validate_image_position(bad)
        except N.NavExportError:
            continue
        raise AssertionError("image_position %r duoc chap nhan" % (bad,))
    # goi tren dia bi sua -> khu hoi vuot dung sai
    good = tmp / "pkg0"
    xj = json.loads((good / X.XNAV_JSON_NAME).read_text(encoding="utf-8"))
    plan = N.read_nav_plan(good / X.NAV_PLAN_NAME)
    bad = copy.deepcopy(xj)
    bad["implants"][0]["transform"]["data"][3] += 1e-5
    try:
        N.xnav_roundtrip_report(plan, bad, xj["navident_research"], image_position=xj["image_position_mm"])
    except N.NavExportError:
        pass
    else:
        raise AssertionError("goi bi sua 1e-5 mm van qua khu hoi")
    log("%s: %d ca fail-closed (affine det<0/NaN/suy bien/shear, image_position NaN/1e9/thieu, truc 0, det=-1, scale=1.1, goi bi sua) deu bi tu choi, khong ghi thu muc" % (key, len(cases) + 4 + 5 + 1))


def gate_check(key, bundle, tmp):
    """Cong duyet Buoc 9 khong bi noi long: ShellSession chua duyet -> xuat bi chan, ReviewGraph khong doi."""
    from ImplantVNLib.logic.shell_logic import ShellSession
    from ImplantVNLib.logic.workflow_gate import WorkflowGateError
    s = ShellSession()
    s.load_real_bundle(bundle)
    before = review_digest(s.gate.graph)
    out = tmp / "gate"
    for actor in ("BAC-SI-TAI-MAY", "ai", "agent-neon"):
        try:
            s.export_xnav_research(out, actor)
        except WorkflowGateError:
            continue
        raise AssertionError("cong duyet bi vuot voi actor %s" % actor)
    check(review_digest(s.gate.graph) == before, "ReviewGraph cua session bi doi")
    check(not out.exists(), "xuat bi chan nhung van ghi file")
    # ReviewGraph rieng: xuat goi KHONG doi trang thai duyet; AI van khong duyet duoc.
    g = make_graph()
    b = review_digest(g)
    from ivn.review import Artifact, ReviewError, ReviewGraph
    g2 = ReviewGraph()
    g2.add(Artifact("x", "k"))
    g2.transition("x", "under_review", by="BAC-SI")
    try:
        g2.transition("x", "approved", by="ai")
    except ReviewError:
        pass
    else:
        raise AssertionError("AI duyet duoc artifact")
    check(review_digest(g) == b, "ReviewGraph doi")
    log("%s: ShellSession chua duyet -> export_xnav_research bi WorkflowGateError cho 3 actor; ReviewGraph bat bien; AI khong duyet duoc" % key)


def mrml_check(key, bundle, repo):
    """Chi chay khi co Slicer app that: IJK->RAS cua MRML node doi chieu voi affine LPS cua bundle, roi xuat tu affine do."""
    import numpy as np
    import slicer
    from ImplantVNLib.logic.mrml_bridge import array_and_affine_lps_to_volume_node, volume_node_to_array_and_affine_lps
    from ivn import nav_export as N
    from ivn import xnav_case_export as X
    aff = np.asarray(bundle.volume_affine_lps, float)
    node = array_and_affine_lps_to_volume_node(bundle.volume_data, aff, name="NAVCHK_" + key.upper())
    try:
        arr, aff2 = volume_node_to_array_and_affine_lps(node)
        err = corner_err(aff, aff2, bundle.volume_data.shape)
        check(err <= TOL_MM, "%s: MRML IJK->RAS->LPS lech %.3e mm" % (key, err))
        check(np.array_equal(arr, bundle.volume_data), "%s: du lieu voxel MRML khac bundle" % key)
        _n, plat, axis, length = poses_for(aff2, bundle.volume_data.shape)[1]
        tmp = Path(tempfile.mkdtemp(prefix="ivn_nav_mrml_"))
        out = tmp / "pkg"
        X.export_xnav_research(out, case_id=bundle.case_id, site_fdi=46, volume=arr, implant_id="mrml-affine", platform_lps=plat,
                               axis_lps=axis, diameter_mm=4.1, length_mm=length, image_affine_lps=aff2,
                               preset_path=preset_with(repo, tmp, "ip.json", IP_ANISO))
        rep = X.verify_xnav_research_package(out)
        check(rep["platform_mm"] <= TOL_MM and rep["apex_mm"] <= TOL_MM and rep["axis_deg"] <= TOL_DEG, "%s: MRML khu hoi" % key)
        log("%s: Slicer %s MRML IJK->RAS->LPS corner err %.2e mm; goi xuat tu affine MRML: platform %.2e mm apex %.2e mm axis %.2e deg" % (
            key, slicer.app.applicationVersion, err, rep["platform_mm"], rep["apex_mm"], rep["axis_deg"]))
    finally:
        slicer.mrmlScene.RemoveNode(node)


def slicer_app():
    try:
        import slicer
        app = getattr(slicer, "app", None)
        if app is not None and getattr(slicer, "mrmlScene", None) is not None:
            return app
    except Exception:  # noqa: BLE001
        pass
    return None


def main():
    repo = Path(_arg("--repo") or Path(__file__).resolve().parents[1]).resolve()
    for p in (str(repo / "slicer" / "ImplantVN"), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import numpy as np
    import ivn
    check(Path(ivn.__file__).resolve().parent == repo / "ivn", "ivn khong tro vao repo: %s" % ivn.__file__)
    app = slicer_app()
    mode = "Slicer %s (headless)" % app.applicationVersion if app is not None else "PythonSlicer"
    log("mode=%s python=%s numpy=%s ivn=%s" % (mode, sys.version.split()[0], np.__version__, ivn.__file__))
    root = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    check(root, "thieu IMPLANTVN_DEMO_BUNDLE_DIR")
    from ImplantVNLib.logic.real_sample import load_real_bundle
    descriptor_check()
    summary = {}
    for key in KEYS:
        bundle = load_real_bundle(Path(root) / key)
        check(bundle.case_key == key, "bundle sai ca: %s" % bundle.case_key)
        worst, pkg_dir, tmp, _geom = run_case(key, bundle, repo, mode)
        gpi = gpi_check(key, pkg_dir)
        negatives(key, bundle, tmp, repo)
        gate_check(key, bundle, tmp)
        if app is not None:
            mrml_check(key, bundle, repo)
        else:
            log("%s: bo qua doi chieu MRML (khong co Slicer app trong PythonSlicer)" % key)
        summary[key] = dict(worst, gpi_mm=gpi)
        del bundle
    log("SUMMARY " + json.dumps({k: {a: float("%.3e" % b) for a, b in v.items()} for k, v in summary.items()}, sort_keys=True))
    log("RESEARCH ONLY / ESTIMATED: pose la pose tong hop trong FOV cua bundle (khong phai pose bac si dat); chua hieu chuan thiet bi dich")
    log("PASS [%s]" % mode)


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        rc = 1
    app_ = slicer_app()
    if app_ is not None:
        import slicer
        slicer.util.exit(rc)
    sys.exit(rc)
