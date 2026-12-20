from dataclasses import replace
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from subsurface_uq.experiments.legacy import patch_variance as experiment
from subsurface_uq.sampling.controlled_fields import KnownMeanConditioner
from subsurface_uq.surrogates.release25 import Release25Surrogate
from test_localized_scan import setup_case


def test_validate_levels_patches_and_native_budget():
    plan = setup_case()[0]
    result = experiment.make_experiment(plan, [1, 0, .5, .25], ["p01-01", "p01-02"], backgrounds=2)
    assert result["variance_levels"] == [0, .25, .5, 1]
    assert result["model_evaluations"] == 2*(1+8*2*3)
    for levels in ([0,1], [1,1,2], [-1,1], [1,np.nan], [True,.5], ["1",.5]):
        with pytest.raises(ValueError, match="(multipliers|levels)"):
            experiment.make_experiment(plan, levels)
    with pytest.raises(ValueError, match="patch IDs"):
        experiment.make_experiment(plan, patch_ids=["p99-00"])
    with pytest.raises(ValueError, match="common draws"):
        experiment.make_experiment(plan, draws=1)


def test_single_pass_reference_features_have_stage2_dimensions():
    k = np.ones((9,11), np.float32)
    calls = []
    class Adapter:
        def predict(self, tensor, fixed):
            calls.append(1)
            return {"temperature": tensor[2:-2,2:-2][None], "streamlines": np.stack([k,2*k])}

    model = Release25Surrogate(Adapter(), None)
    t, streams = model.predict_temperature_with_streamlines(k)
    assert len(calls) == 1 and t.shape == (5,7) and streams.shape == (2,9,11)
    np.testing.assert_array_equal(t, model.predict_temperature(k))


def test_native_maps_paired_scaling_and_resume_through_cli(tmp_path, monkeypatch):
    base, old, readings, sample, _, counts, law = setup_case(backgrounds=2)
    sites = np.array([[6,6]])
    law["indices"] = sites.tolist()
    source = tmp_path/"study"
    case = source/base["case"]["directory"]
    case.mkdir(parents=True)
    metadata = dict(kind="fixture", fixed_run_id="RUN_TEST",
                    release25=dict(random_k=False, cell_size_m=5., background_temperature=10.),
                    paths={"cnn1_dir":"/model"},files_sha256={"/model/weights.pt":"abc"})
    (source/"manifest.json").write_text(json.dumps(dict(model=metadata, configuration=dict(
        reference_id="RUN_TEST", shape=[16,16], cell_size_m=5., compact_storage={"temperature_shape":[8,8]}))))
    (case/"input_summary.json").write_text(json.dumps(law))
    base["source_manifest_sha256"] = experiment.digest(source/"manifest.json")
    base["input_summary_sha256"] = experiment.digest(case/"input_summary.json")
    plan = tmp_path/"scan.json"
    plan.write_text(json.dumps(base))
    output = tmp_path/"sweep"
    args = ["--study-dir",str(source),"--plan",str(plan),"--output-dir",str(output),
            "--patch-ids","p01-01","p01-02","--variance-levels","0",".25",".5","1"]
    experiment.main(args)
    saved = json.loads((output/"experiment.json").read_text())
    assert saved["model_evaluations"] == 98
    assert not (output/"execution.json").exists()
    calls = {"reference":0, "draw":0}
    pattern = np.broadcast_to(np.arange(8.), (8,8))
    def forward(k):
        np.testing.assert_allclose(np.log10(float(k[6,6])), readings[0], atol=1e-7)
        logs = np.log10(k.astype(float))
        return 12 + (logs[5,5]+9)*pattern + (logs[5,9]+9)*(pattern+1)

    def reference(k):
        calls["reference"] += 1
        return forward(k), np.ones((2,12,12))

    def predict(k):
        calls["draw"] += 1
        if calls["draw"] == 4:
            raise InterruptedError("simulate interruption")
        return forward(k)

    class Sampler:
        metadata = {"fixture":True}
        def __init__(self,*args,**kwargs): pass
        def sample_residual(self,seed): return sample(seed)
    model = SimpleNamespace(metadata=metadata, input_shape=old.shape, cell_size_m=5.,
                            surrogate=SimpleNamespace(predict_temperature_with_streamlines=reference),
                            predict_temperature=predict)
    monkeypatch.setattr(experiment,"GSToolsReferenceFFTSampler",Sampler)
    monkeypatch.setattr(experiment,"load_frozen_temperature_model",lambda *a,**kw:model)
    run = ["--study-dir",str(source),"--plan",str(output/"experiment.json"),"--output-dir",str(output),
           "--execute","--model-config","fixture.yaml","--torch-threads","1"]
    with pytest.raises(InterruptedError): experiment.main(run)
    with pytest.raises(ValueError, match="resume"): experiment.main(run)
    with pytest.raises(ValueError, match="context"):
        experiment.main([*run,"--resume","--workers","2"])
    experiment.main([*run,"--resume"])
    assert calls == {"reference":2,"draw":97}  # exactly one interrupted prediction was replayed
    assert counts["samples"] == 9  # 8 shared residuals and one additional fixed background
    assert not list((output/"residuals").glob("*.npz"))
    result = json.loads((output/"result.json").read_text())
    assert result["model_evaluations"] == 98
    assert result["files_sha256"]["report.html"] == experiment.digest(output/"report.html")
    qrows = list(csv.DictReader((output/"variance_response.csv").open()))
    assert len(qrows) == 2*2*4
    for b in range(2):
        group = output/f"background-{b:02}"/"p01-01"
        with np.load(group/"level-02.npz") as data:
            v1, mu1, q1 = data["variance_C2"], data["mean_change_C"], data["regional_means_C"]
        for j, a in enumerate([.25,.5,1.]):
            with np.load(group/f"level-{j:02}.npz") as data:
                np.testing.assert_allclose(data["variance_C2"], a*v1, atol=2e-7)
                np.testing.assert_allclose(data["mean_change_C"], np.sqrt(a)*mu1, atol=2e-7)
        with np.load(group/"scaling.npz") as data:
            np.testing.assert_allclose(data["slope_C2"], v1, atol=2e-7)
            assert data["fit_rmse_C2"].max() < 2e-7
        row = next(r for r in qrows if r["background"]==str(b) and r["patch"]=="p01-01" and float(r["multiplier"])==1.)
        assert float(row["roi_mean_cell_variance_C2"]) == pytest.approx(v1.mean())
        assert float(row["variance_of_roi_mean_C2"]) == pytest.approx(q1.var(ddof=1))
        assert q1.var(ddof=1) < v1.mean()
    with np.load(output/"p01-01-input.npz") as data:
        assert data["unit_variance_log10"][2,2] == 0  # exact well inside perturbation
        assert data["unit_variance_log10"][1,1] > 0
    with pytest.raises(ValueError, match="already complete"): experiment.main([*run,"--resume"])
    assert experiment.digest(source/"manifest.json") == base["source_manifest_sha256"]


def test_nonlinear_variance_response_and_fixed_exterior(tmp_path):
    plan, old, readings, sample, _, _, _ = setup_case()
    system = KnownMeanConditioner(old.shape, old.spec, [[0,0]], mean_log10=-9., cell_size_m=5.)
    selected = experiment.make_experiment(plan, [0.25,0.5,1], ["p01-01"])
    fixed = []
    def reference(k):
        fixed.append(k.copy())
        return np.zeros((8,8)), np.zeros((2,12,12))
    def quadratic(k):
        mask = np.ones(k.shape,bool)
        mask[4:8,4:8] = False
        np.testing.assert_array_equal(k[mask], fixed[0][mask])
        delta = np.log10(float(k[5,5])/float(fixed[0][5,5]))
        return np.full((8,8), delta**2)
    model = SimpleNamespace(surrogate=SimpleNamespace(predict_temperature_with_streamlines=reference),
                            predict_temperature=quadratic)
    bbox, mask = experiment.evaluate(selected,tmp_path,system,readings,sample,model)
    rows = experiment.summarize(selected,tmp_path,bbox,mask)
    variances = np.array([r["variance_of_roi_mean_C2"] for r in rows])
    np.testing.assert_allclose(variances, variances[-1]*np.array([0,.25,.5,1])**2,rtol=2e-5)
    with np.load(tmp_path/"background-00/p01-01/scaling.npz") as data:
        assert np.all(data["fit_rmse_C2"] > 0)


@pytest.mark.parametrize("wells", [[], [[0, 0], [4, 6], [10, 7], [15, 15]]])
def test_restricted_residual_equals_full_grid_matheron_update(wells):
    plan, old, *_ = setup_case()
    system = KnownMeanConditioner(old.shape, replace(old.spec, angle_deg=33),
                                  np.array(wells, dtype=int).reshape(-1, 2),
                                  mean_log10=-9., cell_size_m=5.)
    observations = np.linspace(-8.85, -9.14, len(wells))
    prior = np.random.default_rng(314).normal(size=old.shape)
    full = (experiment.condition_base(system, observations, prior)
            - experiment.condition_base(system, observations, np.zeros_like(prior)))
    patches = plan["scan"]["patches"]
    windows = {p["id"]: experiment.scan.taper_window((4, 4), .15) for p in patches}
    actual = experiment.tapered_residuals(system, prior, patches, windows)
    for patch in patches:
        r0, r1, c0, c1 = patch["bbox"]
        key = patch["id"]
        np.testing.assert_allclose(actual[key], windows[key] * full[r0:r1, c0:c1], atol=4e-15)
