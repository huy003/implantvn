import numpy as np
import pytest

from ivn import frames
from ivn.report_guard import check_text, guard
from ivn.review import Artifact, ReviewError, ReviewGraph


# --- frames -----------------------------------------------------------------
def test_lps_ras_roundtrip_points_and_matrix():
    p = np.array([[10.0, -5.0, 3.0]])
    assert frames.ras_to_lps_points(frames.lps_to_ras_points(p)) == pytest.approx(p)
    th = np.deg2rad(20)
    m = np.eye(4); m[:3, :3] = [[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]; m[:3, 3] = [1, 2, 3]
    # áp transform trong LPS rồi đổi sang RAS == đổi điểm sang RAS rồi áp transform đã đổi
    a = frames.lps_to_ras_points(frames.apply(m, p))
    b = frames.apply(frames.lps_to_ras_matrix(m), frames.lps_to_ras_points(p))
    assert a == pytest.approx(b)


def test_reflection_and_scale_rejected():
    flip = np.diag([-1.0, 1, 1, 1])
    with pytest.raises(frames.FrameError, match="phản chiếu"):
        frames.assert_rigid(flip)
    with pytest.raises(frames.FrameError, match="scale"):
        frames.assert_rigid(np.diag([1000.0, 1000, 1000, 1]))  # IOS mét -> mm nhầm
    frames.assert_rigid(np.eye(4))


# --- review state machine ----------------------------------------------------
def _graph():
    g = ReviewGraph()
    g.add(Artifact("canal", "mask"))
    g.add(Artifact("implant1", "implant_plan", depends_on=["canal"]))
    g.add(Artifact("report", "report", depends_on=["implant1"]))
    return g


def test_cannot_approve_before_upstream_and_ai_cannot_approve():
    g = _graph()
    g.transition("implant1", "under_review", by="dr_a")
    with pytest.raises(ReviewError, match="upstream"):
        g.transition("implant1", "approved", by="dr_a")
    g.transition("canal", "under_review", by="dr_a")
    with pytest.raises(ReviewError, match="AI"):
        g.transition("canal", "approved", by="agent-gemini-3")
    g.transition("canal", "approved", by="dr_a")
    g.transition("implant1", "approved", by="dr_a")


def test_editing_mask_supersedes_downstream_and_blocks_report():
    g = _graph()
    for a in ("canal", "implant1", "report"):
        g.transition(a, "under_review", by="dr_a"); g.transition(a, "approved", by="dr_a")
    assert g.can_render("report")
    hit = g.new_version("canal", by="dr_a")
    assert set(hit) == {"implant1", "report"}
    assert not g.can_render("report")
    assert any(e["to"] == "superseded" for e in g.log)


# --- report guard ------------------------------------------------------------
CASE = {"site_fdi": 46, "measurements": [{"value_mm": 4.6}], "augmentation": {"planned_volume_mm3": 73.8},
        "cost": {"total_vnd": 25000000}, "approved": True}


def test_guard_passes_numbers_from_case():
    txt = "Răng 46: khoảng cách tới ống thần kinh 4,6 mm; thể tích ghép dự kiến 73.8 mm³; tổng 25.000.000 VND. Phương án 1."
    assert check_text(txt, CASE) == []


def test_guard_catches_invented_numbers():
    txt = "Khoảng cách an toàn 2 mm, mật độ xương 850 HU, tỷ lệ thành công 98%."
    bad = check_text(txt, CASE)
    assert any("850" in b for b in bad) and any("98" in b for b in bad) and any("2 mm" in b for b in bad)
    out, _ = guard(txt, CASE, fallback="[văn mẫu]")
    assert out == "[văn mẫu]"
