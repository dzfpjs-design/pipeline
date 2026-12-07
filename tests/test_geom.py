import numpy as np
import pytest

from pipeextract.config import Params
from pipeextract.decide import decide_cylinder
from pipeextract.geom import circles_from_triplets, interval_separation
from pipeextract.merge import can_merge
from pipeextract.models import Segment


def test_three_point_circle():
    p1 = np.array([[1.0, 0.0]])
    p2 = np.array([[0.0, 1.0]])
    p3 = np.array([[-1.0, 0.0]])
    cx, cy, r, valid = circles_from_triplets(p1, p2, p3)
    assert valid[0]
    assert abs(cx[0]) < 1e-6
    assert abs(cy[0]) < 1e-6
    assert abs(r[0] - 1.0) < 1e-6


def test_interval_gap_and_overlap():
    assert interval_separation(0, 1, 1.4, 2) == pytest.approx(0.4)
    assert interval_separation(0, 2, 0.5, 1.2) < 0


def test_partial_large_arc_is_not_an_accepted_pipe():
    status, reason, klass = decide_cylinder(
        radius=1.6,
        direction_z=1.0,
        angular_cov=0.19,
        contig_frac=0.9,
        rms=0.01,
        length=1.2,
        inliers=400,
        linearity=3.0,
        params=Params(),
    )
    assert status == "rejected" or klass != "pipe"
    assert klass != "pipe" or status != "accepted"


def test_overlapping_cylinders_merge_but_separated_pipes_do_not():
    params = Params()
    a = _seg(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 0.10, 2.0)
    overlap = _seg(np.array([0.2, 0.04, 0.0]), np.array([1.0, 0.0, 0.0]), 0.10, 1.6)
    beside = _seg(np.array([0.0, 0.22, 0.0]), np.array([1.0, 0.0, 0.0]), 0.10, 2.0)
    assert can_merge(a, overlap, params)
    assert can_merge(a, beside, params) is False


def test_parallel_segments_do_not_merge():
    params = Params()
    a = _seg(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 0.05, 2.0)
    b = _seg(np.array([0.0, 0.25, 0.0]), np.array([1.0, 0.0, 0.0]), 0.05, 2.0)
    assert can_merge(a, b, params) is False


def test_collinear_overlap_merges():
    params = Params()
    a = _seg(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), 0.05, 2.0)
    b = _seg(np.array([1.7, 0.01, 1.0]), np.array([1.0, 0.0, 0.0]), 0.051, 2.0)
    assert can_merge(a, b, params) is True


def _seg(point, direction, radius, length):
    return Segment(
        class_name="pipe",
        status="accepted",
        shell_radius_m=radius,
        axis_point=np.asarray(point, dtype=np.float64),
        direction=np.asarray(direction, dtype=np.float64),
        s_min=0.0,
        s_max=length,
        rms_m=0.004,
        p95_m=0.01,
        angular_coverage=0.8,
        angular_bins=36,
        angular_bins_hit=28,
        angle_mask=np.ones(36, dtype=bool),
        longitudinal_coverage=1.0,
        inlier_count=500,
    )
