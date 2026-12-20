import numpy as np
import pytest

from subsurface_uq.experiments.legacy.gradual_matching import anchor_field, scan_path
from subsurface_uq.experiments.legacy.refine_matching import refine_joint
from subsurface_uq.sampling.borehole_residual import BoreholeLaw
from subsurface_uq.sampling.gstools_reference import GSToolsReferenceSpec


@pytest.mark.parametrize("fraction", [0.,.6,1.])
def test_map_anchor_observation_model(fraction):
    ref=np.full((7,8),-9.)
    cells=np.array([[3,4]])
    wells=np.array([-8.5])
    law=BoreholeLaw(-9.,.7,GSToolsReferenceSpec("gaussian",10.,15.,sigma_R=1.),fraction)
    anchor=anchor_field(ref,cells,wells,5.,law)
    np.testing.assert_allclose(anchor[3,4],-9.+(1-fraction)*.5)
    assert abs(anchor[0,0]+9.) <= abs(anchor[3,4]+9.)
    if fraction==0.:
        start=ref.copy()
        start[3,4]=wells[0]
        for alpha in np.linspace(0,1,7):
            assert ((1-alpha)*start+alpha*anchor)[3,4]==pytest.approx(wells[0])


def test_scan_refines_each_observed_crossing_even_if_other_limit_fails():
    def evaluate(a):
        return dict(alpha=a,rmse_C=abs(a-.5),plume_rmse_C=1-a)
    rows=scan_path(evaluate,4,2,.19,.3)
    alphas=[r["alpha"] for r in rows]
    assert set([0.,.25,.5,.75,1.]).issubset(alphas)
    assert {5/16,6/16,11/16,12/16}.issubset(alphas)
    assert len(alphas)==len(set(alphas))
    for a,b in zip(rows,rows[1:]):
        if (a["rmse_C"]<=.19)!=(b["rmse_C"]<=.19) or (a["plume_rmse_C"]<=.3)!=(b["plume_rmse_C"]<=.3):
            assert b["alpha"]-a["alpha"]==pytest.approx(1/16)


def test_all_passing_path_still_spans_full_range():
    vals=scan_path(lambda a:dict(alpha=a,rmse_C=0.,plume_rmse_C=0.),4,3,.2,.6)
    assert [r["alpha"] for r in vals]==[0,.25,.5,.75,1.]


def test_joint_refinement_tracks_exits_and_reentries():
    def point(alpha):
        return {"alpha": alpha, "accepted": 0.1 <= alpha <= 0.3 or alpha >= 0.86}

    grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    new_alphas = []

    def evaluate(alpha):
        assert alpha not in grid and alpha not in new_alphas
        new_alphas.append(alpha)
        return point(alpha)

    rows = refine_joint([point(alpha) for alpha in grid], evaluate, 1 / 64)
    brackets = [
        (left["alpha"], right["alpha"])
        for left, right in zip(rows, rows[1:])
        if left["accepted"] != right["accepted"]
    ]
    assert len(brackets) == 3
    for (left, right), crossing in zip(brackets, (0.1, 0.3, 0.86)):
        assert left <= crossing <= right
        assert right - left <= 1 / 64
