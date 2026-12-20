import csv
from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pytest

from subsurface_uq.experiments.legacy import covariance_orientation as orientation
from subsurface_uq.visualization.covariance_orientation import render
from subsurface_uq.sampling.controlled_fields import KnownMeanConditioner
from subsurface_uq.sampling.gstools_reference import GSToolsReferenceSpec


def example():
    spec = GSToolsReferenceSpec("gaussian", 1.2, 2.4, sigma_R=.14, angle_deg=17)
    sites = np.array([[1, 1], [2, 2], [1, 7], [2, 8], [6, 2], [7, 1], [8, 7], [9, 8]])
    system = KnownMeanConditioner((12, 13), spec, sites, mean_log10=-9., cell_size_m=1.)
    readings = np.array([-9.1, -9.12, -8.8, -8.82, -8.97, -9.01, -9.08, -9.1])
    return system, readings


def test_axis_convention_equal_area_and_prior_moments():
    base, _ = example()
    laws = orientation.scenarios(base.spec, -90)
    for law in laws.values():
        assert law.sigma_R == base.spec.sigma_R and law.family == base.spec.family
        assert law.ell_col_m*law.ell_row_m == pytest.approx(base.spec.ell_col_m*base.spec.ell_row_m)
        assert law.correlation(0,0) == 1
    iso, along, across = laws.values()
    assert iso.correlation(3,0) == pytest.approx(iso.correlation(0,3))
    assert along.correlation(3,0) > along.correlation(0,3)
    assert along.correlation(3,0) == pytest.approx(across.correlation(0,3))
    assert orientation.scenarios(base.spec, 270) == laws
    with pytest.raises(ValueError, match="Distinct axes"):
        orientation.scenarios(iso, 0)
    override = orientation.scenarios(iso, 32, axis_ratio=3)["aligned"]
    assert override.ell_col_m / override.ell_row_m == pytest.approx(3.)


def test_spatial_holdouts_geometry_and_independent_kriging():
    base, y = example()
    laws = orientation.scenarios(base.spec, 23)
    splits = orientation.spatial_folds(base, 2, 5., 1., 22)
    np.testing.assert_array_equal(np.sort(np.concatenate([v for _,v in splits])), np.arange(len(y)))
    for train,test in splits:
        assert set(train).isdisjoint(test)
        test_blocks = np.unique(base.indices[test]//5,axis=0)
        for block in test_blocks:
            in_buffer = ((base.indices[train] >= block*5-1) & (base.indices[train] < (block+1)*5+1)).all(axis=1)
            assert not in_buffer.any()
    records, scores = orientation.validate_wells(base,y,laws,splits)
    for row in records:
        name, fold, i = row["scenario"], row["fold"], row["site_index"]
        law = laws[name]
        train, test = splits[fold]
        assert i in test
        d = base.indices[train,None] - base.indices[None,train]
        R = law.correlation(d[...,0],d[...,1])
        d = base.indices[train] - base.indices[i]
        cross = law.correlation(d[:,0],d[:,1])
        mean = base.mean_log10 + cross @ np.linalg.solve(R,y[train]-base.mean_log10)
        var = law.sigma_R**2*(1-cross @ np.linalg.solve(R,cross))
        assert row["predicted_log10"] == pytest.approx(mean)
        assert row["sd_log10"]**2 == pytest.approx(var)
        assert scores[name]["n_points"] == len(y)
    with pytest.raises(ValueError, match="no training"):
        orientation.spatial_folds(base, 2, 5., 100., 22)


def test_archive_to_temperature_and_recovery(tmp_path, monkeypatch):
    base, y = example()
    source, target = tmp_path/"study", tmp_path/"orientation"
    case = source/"A"
    case.mkdir(parents=True)
    prior = asdict(base.spec)
    metadata = dict(kind="fixture", fixed_run_id="RUN_TEST", release25=dict(cell_size_m=1.),
                    paths={"cnn1_dir":"/test"}, files_sha256={"/test/model":"test-sha"})
    cfg = dict(reference_id="RUN_TEST",shape=list(base.shape),cell_size_m=1.,paired_embedding_shape=[64,64],
               scenarios={"A":dict(covariance=prior,mean_log10_k=base.mean_log10)},
               compact_storage={"temperature_shape":[2,3]})
    (source/"manifest.json").write_text(json.dumps(dict(configuration=cfg,model=metadata,study_id="fixture")))
    law = dict(scenario="A",covariance=prior,known_mean_log10=base.mean_log10,
               n_measurements=len(y),indices=base.indices.tolist(),observed_log10_k=y.tolist())
    path = case/"input_summary.json"
    path.write_text(json.dumps(law))
    (case/"input_files.json").write_text(json.dumps({"input_summary.json":orientation.digest(path)}))
    cmd = ["--study-dir",str(source),"--case","A","--output-dir",str(target),"--flow-angle-deg","90",
           "--folds","2","--block-size-m","5","--seed","22"]
    orientation.main(cmd)
    assert len(list(csv.DictReader((target/"withheld_wells.csv").read_text().splitlines()))) == 3*len(y)
    assert not (target/"execution.json").exists()
    with pytest.raises(ValueError,match="Settings"):
        orientation.main([*cmd,"--flow-angle-deg","10"])
    seen = []
    interrupted = []
    def forward(k):
        if len(seen)==4 and not interrupted:
            interrupted.append(True)
            raise InterruptedError()
        logs = np.log10(k.astype(float))
        np.testing.assert_allclose(logs[tuple(base.indices.T)],y,atol=1e-6)
        t = 11 + logs[3:5, 3:6] - base.mean_log10
        seen.append((logs.mean(),logs.var(),t.copy()))
        return t

    model = SimpleNamespace(metadata=metadata,input_shape=base.shape,cell_size_m=1.,predict_temperature=forward)
    monkeypatch.setattr(orientation,"load_frozen_temperature_model",lambda *args,**kw:model)
    run = [*cmd,"--propagate","--draws","4","--batch-size","3","--roi","0","2","1","3",
           "--model-config","fixture.yaml","--workers","1","--torch-threads","1"]
    with pytest.raises(InterruptedError):
        orientation.main(run)
    assert (target/"isotropic/metrics.json").is_file()
    assert not (target/"transverse").exists() and not (target/"result.json").exists()
    orientation.main(run)
    assert len(seen)==12
    plan=json.loads((target/"plan.json").read_text())
    comparison=list(csv.DictReader((target/"temperature_comparison.csv").read_text().splitlines()))
    for n,row in enumerate(comparison):
        folder=target/row["scenario"]
        batch=seen[4*n:4*n+4]
        draws=list(csv.DictReader((folder/"draws.csv").read_text().splitlines()))
        seeds=[int(r["seed"]) for r in draws]
        assert seeds == [orientation.seed_for(plan["seed"],"orientation",i) for i in range(4)]
        np.testing.assert_allclose([float(r["field_mean_log10"]) for r in draws],[v[0] for v in batch])
        np.testing.assert_allclose([float(r["field_variance_log10"]) for r in draws],[v[1] for v in batch])
        assert np.ptp([v[0] for v in batch]) > 0 and np.ptp([v[1] for v in batch]) > 0
        t=np.stack([v[2] for v in batch])
        with np.load(folder/"temperature.npz") as maps:
            np.testing.assert_allclose(maps["mean_C"],t.mean(axis=0))
            np.testing.assert_allclose(maps["variance_C2"],t.var(axis=0,ddof=1))
        roi=t[:,:,1:]
        assert float(row["roi_mean_cell_variance_C2"]) == pytest.approx(roi.var(axis=0,ddof=1).mean())
        assert float(row["variance_of_roi_mean_C2"]) == pytest.approx(roi.mean(axis=(1,2)).var(ddof=1))
    assert json.loads((target/"result.json").read_text())["model_evaluations"] == 12
    orientation.main(run)
    assert len(seen)==12
    html=render(target).read_text(encoding="utf8")
    assert "data:image/png;base64," in html
    assert "8 exact point readings" in html and "4 paired conditional draws" in html
    with pytest.raises(ValueError,match="execution.json"):
        orientation.main([*run,"--draws","6"])
    (target/"aligned/draws.csv").write_text("changed")
    with pytest.raises(ValueError,match="product changed"):
        orientation.main(run)

    # Registered observations replace, rather than augment, the archived readings.
    alternate=tmp_path/"wells.csv"
    alternate.write_text("row,column,log10_permeability\n1,2,-9\n8,9,-8.95\n")
    out=tmp_path/"alternative"
    orientation.main([*cmd,"--readings-csv",str(alternate),"--output-dir",str(out)])
    imported=json.loads((out/"plan.json").read_text())
    assert imported["readings_source"]=="registered CSV"
    assert imported["source_sha256"]["readings_csv"]==orientation.digest(alternate)
    held=list(csv.DictReader((out/"withheld_wells.csv").read_text().splitlines()))
    assert {(r["row"],r["column"]) for r in held}=={("1","2"),("8","9")}
    with pytest.raises(ValueError,match="outside the source"):
        orientation.main([*cmd,"--output-dir",str(source/"unsafe")])
    path.write_text("{}")
    with pytest.raises(ValueError,match="ledger"):
        orientation.main(cmd)
