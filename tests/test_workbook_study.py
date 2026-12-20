import csv
import json

import numpy as np
import openpyxl
import pytest

from subsurface_uq.experiments.legacy import workbook_study as study
from subsurface_uq.sampling.munich_measurements import load_munich_hydraulic_conductivity_measurements
from subsurface_uq.sampling.workbook_prior import fit_wells, measurement_tiles, read_grid_manifest, site_observations
from subsurface_uq.visualization.workbook_study import render, variance_response


def workbook(path):
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "kf_werte_180223"
    sheet.append(["Ob_Id","Rechtswert","Hochwert","BEARBEITER","KF Wert","Landkreis","Strategrap","GW_Zustand"])
    for off in (0, 100):
        for j,(r,c) in enumerate([(0,0),(1,4),(3,10),(6,2),(7,8),(9,5),(11,11)]):
            for duplicate in range(2 if j==0 else 1):
                sheet.append([j, 1000+off+5*(c+.5), 5000-5*(r+.5),"source", .0007*(j+duplicate+1),
                              "district","q","ungespannt" if j != 6 else "gespannt"])
    book.save(path)


def grid(x):
    return dict(shape=[12,12], corner_xy_m=[x,5000], row_step_xy_m=[0,-5], col_step_xy_m=[5,0],
                source="independent surveyed corner and grid axes, test fixture")


class LocalModel:
    metadata = {"fixed_run_id": "RUN_0"}
    def predict_temperature(self, k):
        return np.log10(k[6:,6:].astype(float))+20.
    def normalization_diagnostics(self, k):
        return {key: {"fraction_above":0., "fraction_below":0.} for key in ("cnn1","cnn3")}


def test_boreholes_only_full_study(tmp_path, monkeypatch):
    xlsx = tmp_path/"holes.xlsx"
    workbook(xlsx)
    geo = tmp_path/"survey.json"
    geo.write_text(json.dumps(dict(geometry_source="independent_projected_geometry",
                                   sites={"RUN_0":grid(1000),"SITE_1":grid(1100)})))
    operating = tmp_path/"operating.json"
    operating.write_text(json.dumps({"RUN_0":{"test":"declared independently"}}))
    def model(*args, reference_id, operating_conditions, scenario_shape, **kwargs):
        assert reference_id=="RUN_0" and operating_conditions=={"test":"declared independently"} and scenario_shape==(12,12)
        return LocalModel()
    monkeypatch.setattr(study, "load_frozen_temperature_model", model)
    out = tmp_path/"out"
    # This root has no maps, catalogs, registration archives or prepared tensors.
    argv = ["--root",str(tmp_path),"--workbook",str(xlsx),"--site-grids",str(geo),
            "--output-dir",str(out),"--workers","1","--block-m","15","--levels",".25","1",
            "--operating-conditions",str(operating),"--save-draws"]
    study.main(argv)
    a = json.loads((out/"RUN_0/result.json").read_text())
    b = json.loads((out/"SITE_1/result.json").read_text())
    assert b["temperature"] is None and not a["interpolated_map_used"]
    assert a["eligible_cells"]==6 and a["temperature"]["model_evaluations"]==37
    obs = np.array(a["measured_law"]["observed_log10_k"])
    assert obs[0]==pytest.approx((np.log10(.0007/7.5e6)+np.log10(.0014/7.5e6))/2)
    assert a["measured_law"]["excel_rows"][0]==[2,3]
    assert a["measured_law"]["variance_log10_k"]==pytest.approx(obs.var())
    assert a["max_well_error_log10"]<1e-6
    cells=tuple(np.array(a["measured_law"]["indices_rc"]).T)
    median=np.load(out/"RUN_0/conditional_median_permeability_m2.npy")
    draws=np.load(out/"RUN_0/conditional_draws_m2.npy")
    np.testing.assert_allclose(np.log10(median[cells].astype(float)),obs,rtol=0,atol=1e-6)
    assert draws.shape==(4,12,12)
    v = np.load(out/"RUN_0/conditional_variance_log10.npy")
    assert np.max(v[tuple(np.array(a["measured_law"]["indices_rc"]).T)])<1e-12
    assert {r["region"] for r in a["sensitivity"] if r["output_mean_cell_variance_C2"]>0}=={"r1c1","whole"}
    fit = next(f for f in variance_response(a) if f["patch"]=="r1c1")
    assert fit["gain_C2_per_squared_log10_k"]==pytest.approx(1.,abs=1e-5)
    assert fit["max_abs_fit_error_C2"]<1e-7
    report=out/"study.pdf"
    render(out,report)
    assert report.read_bytes().startswith(b"%PDF-")
    with (out/"study_variance_response.csv").open() as stream:
        assert len(list(csv.DictReader(stream)))==4
    monkeypatch.setattr(study,"conditional_inputs",lambda *a:pytest.fail("unnecessary repeat draw"))
    study.main(argv)
    with pytest.raises(ValueError,match="Different settings"):
        study.main([*argv,"--seed","99"])
    (out/"RUN_0/sensitivity.csv").write_text("changed")
    with pytest.raises(ValueError,match="Changed output"):
        study.main(argv)


def test_refit_excludes_heldout_values():
    rng=np.random.default_rng(12)
    rc=np.column_stack(np.unravel_index(rng.choice(400,45,replace=False),(20,20)))
    locations=rc*5.
    logs=rng.normal(size=len(rc))
    a=study.validate_wells((20,20),rc,logs,locations,5.,151,20.)
    test=np.array(a["folds"])==0
    logs[test]+=12.
    b=study.validate_wells((20,20),rc,logs,locations,5.,151,20.)
    assert a["training_fits"][0]==b["training_fits"][0]
    np.testing.assert_array_equal(np.array(a["predicted_log10"])[test],np.array(b["predicted_log10"])[test])


def test_tiling_is_deterministic_and_survey_axes_can_rotate(tmp_path):
    p=tmp_path/"holes.xlsx"
    workbook(p)
    d,_=load_munich_hydraulic_conductivity_measurements(p)
    a=measurement_tiles(d.coordinates_xy_m,200.,5.,1)
    assert a==measurement_tiles(d.coordinates_xy_m[::-1],200.,5.,1)
    assert list(a)==["SITE_1"]
    cells,*_=site_observations(d,grid(1000))
    # Rotate the native axes by 90 degrees about the same footprint.
    other=dict(grid(1000),corner_xy_m=[1000,4940],row_step_xy_m=[5,0],col_step_xy_m=[0,5])
    rotated,*_=site_observations(d,other)
    assert set(map(tuple,rotated))==set((c,11-r) for r,c in cells)
    with pytest.raises(ValueError,match="independently sourced"):
        read_grid_manifest({"runs":[{"run":"RUN_4","status":"registered"}]})
    with pytest.raises(SystemExit):
        study.main(["--workbook",str(p),"--runs","RUN_4","--output-dir",str(tmp_path/"out")])


def test_directional_fit_uses_measured_offsets_and_canonical_angle():
    rng=np.random.default_rng(320)
    sites=rng.uniform(0,100,(180,2))
    from subsurface_uq.sampling.gstools_reference import GSToolsReferenceSpec
    prior=GSToolsReferenceSpec("exponential_radial",5.,55.,angle_deg=37.)
    dr,dc=(sites[:,None]-sites[None,:]).transpose(2,0,1)
    sample=np.linalg.cholesky(prior.correlation(dr,dc))@rng.normal(size=len(sites))
    fit=fit_wells(sites,sample)
    assert fit.diagnostics["selected"]=="anisotropic_exponential"
    assert fit.covariance.ell_col_m>fit.covariance.ell_row_m
    assert abs((fit.covariance.angle_deg-37.+90.)%180.-90.)<25.


def test_unresolved_direction_is_recorded_and_excluded(monkeypatch):
    from types import SimpleNamespace
    from subsurface_uq.sampling import workbook_prior

    def unresolved(objective, initial, bounds, method):
        return SimpleNamespace(success=True, fun=-1e6, x=np.array([initial[0],bounds[1][1],initial[2]]))
    monkeypatch.setattr(workbook_prior, "minimize", unresolved)
    rc = np.array([(1,2),(4,5),(2,8),(10,2),(8,9),(3,4),(1,3)],dtype=float)
    fit = fit_wells(rc,np.array([-.7,.2,.4,-1.2,.1,.6,-.5]))
    assert fit.diagnostics["selected"] != "anisotropic_exponential"
    assert "anisotropic_exponential" in fit.diagnostics["unresolved_candidates"]


def test_gaussian_kernel_uses_same_law_for_likelihood_holdout_and_draws(tmp_path):
    from scipy.linalg import solve_triangular
    from threadpoolctl import threadpool_limits

    # A collinear, alternating signal favours independence; forcing a kernel must
    # keep the independent score available while actually using Gaussian draws.
    rc = np.column_stack((np.arange(12), np.full(12, 4)))
    xy = rc.astype(float) * 5.
    logs = -9. + np.tile([-.3, .3], 6)
    with threadpool_limits(limits=1):
        fit = fit_wells(xy, logs, kernel="gaussian", require_spatial=True)
        assert fit.covariance.family == "gaussian"
        assert fit.diagnostics["preferred_by_bic"] == "independent_cells"
        assert fit_wells(xy, logs, kernel="gaussian").covariance is None
        ell = fit.covariance.ell_row_m
        dist2 = ((xy[:, None, :] - xy[None, :, :])**2).sum(axis=2)
        chol = np.linalg.cholesky(np.exp(-dist2/(2*ell**2)))
        z = solve_triangular(chol, (logs-fit.mean)/fit.sd, lower=True)
        expected = 2*np.log(chol.diagonal()).sum() + z@z + np.log(len(logs))
        assert fit.diagnostics["bic_up_to_common_constant"]["isotropic_gaussian"] == pytest.approx(expected)
        forced = study.validate_wells((12,12), rc, logs, xy, 5., 22, 10., kernel="gaussian", require_spatial=True)
        automatic = study.validate_wells((12,12), rc, logs, xy, 5., 22, 10., kernel="gaussian")
        assert forced["bic_selected_predicted_log10"] == pytest.approx(automatic["predicted_log10"])
        assert all(f["covariance"]["family"] == "gaussian" for f in forced["training_fits"])
        fields, meta = study.conditional_inputs(tmp_path, (12,12), 5., fit, rc, logs, [19,20], 1)
        try:
            assert meta["spec"]["family"] == "gaussian"
            for field in fields:
                np.testing.assert_allclose(np.log10(field[tuple(rc.T)].astype(float)), logs, atol=1e-6, rtol=0.)
            assert not np.array_equal(fields[1], fields[2])
        finally:
            fields._mmap.close()
