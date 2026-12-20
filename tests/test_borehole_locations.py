import csv
import json
from argparse import Namespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

from subsurface_uq.experiments.legacy.borehole_locations import (
    DIVISOR, evaluate_scores, features, local_variance, run, select_locations,
)
from subsurface_uq.sampling.raster_registration import coarse_match, register_reference


def test_scores_and_spacing_include_documented_neighbours():
    field = np.arange(100,dtype=float).reshape(10,10)
    field[0,0] = np.nan
    var = local_variance(field, 1)
    assert np.isnan(var[0,0])
    assert var[4,4] == pytest.approx(np.var(field[3:6,3:6]))
    f = features(7.,2., [np.array([0.,7.,7.,12.]),np.array([2.,2.])])
    assert all(float(v)==.5 for v in f.values())
    points = np.array([[0,0],[0,1],[0,2],[1,4],[5,0],[7,7]])
    scores = np.array([0.,1.,.7,.8,.8,.4])
    selected = select_locations(points,scores,[(0,0),(0,1)],4,3)
    assert selected == [(0,0),(0,1),(1,4),(5,0)]
    with pytest.raises(ValueError, match="Only"):
        select_locations(points,scores,[],7,2)


def test_score_comparison_excludes_geographic_blocks_and_colocated_cells():
    level = np.arange(64,dtype=float).reshape(8,8)
    var = level[::-1].copy()
    rows = [dict(eligible_positive_q_unconfined=True,parent_row=r,parent_column=c)
            for r,c in [(3,3),(3,3),(0,7)]]
    blocks,scores = evaluate_scores(rows,level,var,[np.sort(level.ravel()),np.sort(var.ravel())],
                                    4,{(0,1)}, .05, 2., 1.)
    assert len(blocks)==4
    assert scores["high_k"]["sites"]==1
    assert scores["high_k"]["equal_block_concordance"] == pytest.approx(15.5/16)


def test_ambiguous_repeat_and_flat_texture():
    rng = np.random.default_rng(811)
    tile = np.exp(gaussian_filter(rng.normal(size=(64,64)), 1.1))
    repeated = np.tile(tile,(2,3))
    registration = register_reference(repeated,tile/DIVISOR,20.,20.)
    assert not registration["accepted"]
    with pytest.raises(ValueError,match="texture"):
        coarse_match(tile,np.ones((40,40)),1.)


def test_end_to_end_known_rotated_footprint_and_measured_vs_map_values(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    openpyxl = pytest.importorskip("openpyxl")
    rng = np.random.default_rng(31)
    p = np.exp(-5 + gaussian_filter(rng.normal(size=(160,180)), 1.2))
    ref = np.rot90(p[40:112,50:122],1) / DIVISOR
    np.save(tmp_path/"RUN_test.npy",ref)
    tif = tmp_path/"parent.tif"
    transform = rasterio.transform.from_origin(4450000,5330000,20,20)
    with rasterio.open(tif,"w",driver="GTiff",height=160,width=180,count=1,dtype="float32",
                       crs="EPSG:5678",transform=transform) as ds:
        ds.write(p.astype("float32"),1)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "kf_werte_180223"
    ws.append(["Ob_Id","Rechtswert","Hochwert","BEARBEITER","KF Wert","Landkreis","Strategrap","GW_Zustand"])
    # r=12,c=18 in the rotated RUN maps to parent r=58,c=109.
    for n,(r,c,kh) in enumerate([(58,109,.003),(58,109,.009),(80,60,None),(140,160,.008)]):
        x,y = transform*(c+.5,r+.5)
        ws.append([str(n),x,y,"x",kh,"x","q","ungespannt"])
    wb.save(tmp_path/"sites.xlsx")
    out = tmp_path/"result"
    args = Namespace(reference=tmp_path/"RUN_test.npy",parent=tif,workbook=tmp_path/"sites.xlsx",
                     output_dir=out,count=35,cell_m=20.,radius_m=40.,min_spacing_m=60.,
                     block_m=300.,method="auto")
    summary = run(args)
    assert summary["registration"]["accepted"]
    assert summary["in_footprint_records"] == 3
    assert summary["selected"] == {"workbook_eligible":1,"workbook_other_record":1,"ranked_proxy":33}
    with (out/"candidates.csv").open() as f:
        rows = list(csv.DictReader(f))
    coords = np.array([[int(x["row"]),int(x["column"])] for x in rows])
    assert tuple(coords[0]) == (12,18)
    assert rows[0]["excel_rows"] == "2|3"
    assert len(set(map(tuple, coords))) == 35
    assert np.min(cdist(coords[2:], coords) + np.eye(35)[2:]*100) >= 3
    np.testing.assert_allclose([float(x["log10_permeability"]) for x in rows],np.log10(ref[tuple(coords.T)]))
    assert {x["value_source"] for x in rows} == {"interpolated_RUN_map"}
    assert json.loads((out/"summary.json").read_text())["selected"] == summary["selected"]
    # The default command exports real workbook records. The repeated site must survive
    # at row level and reduce to a single traceable conditioning input.
    from zipfile import ZipFile
    from io import StringIO
    from subsurface_uq.experiments.legacy.borehole_locations import main

    mapped = tmp_path/"documented"
    base = ["--workbook",str(args.workbook),"--parent",str(tif),"--output-dir",str(mapped)]
    assert main(base+["--reference",str(args.reference),"--cell-m","20"]) == 0
    with ZipFile(mapped/"workbook_mapping.zip") as bundle:
        def table(name):
            return list(csv.DictReader(StringIO(bundle.read(name).decode())))
        lineage = table("workbook_matches.csv")
        assert [r["excel_row"] for r in lineage] == ["2","3","4"]
        assert [(int(r["row"]),int(r["column"])) for r in lineage[:2]] == [(12,18)]*2
        assert lineage[-1]["hydraulic_conductivity_m_s"] == ""
        cells = table("RUN_test/eligible_readings.csv")
        assert len(cells) == 1 and cells[0]["excel_rows"] == "2|3"
        assert float(cells[0]["log10_permeability"]) == pytest.approx(np.log10(np.sqrt(.003*.009)/DIVISOR))
        assert not any("candidate" in n for n in bundle.namelist())


def test_dataset_mode_accounts_for_missing_and_empty_runs(tmp_path, monkeypatch):
    from zipfile import ZipFile
    import yaml
    from subsurface_uq.experiments.legacy import workbook_sites as ws
    from subsurface_uq.experiments.legacy.borehole_locations import main

    root = tmp_path/"dataset"
    root.mkdir()
    (root/"settings.yaml").write_text(yaml.safe_dump({"grid":{"resolution":5}}))
    fields = {"RUN_7":np.ones((4,4)),"RUN_3":np.ones((4,4))*2}
    for name in ("RUN_3","RUN_7","RUN_15"):
        path = root/name
        path.mkdir()
        if name != "RUN_15":
            (path/"permeability.h5").touch()
    source = tmp_path/"workbook.xlsx"
    source.touch()
    geo = dict(crs="EPSG:5678",affine_transform=[20,0,0,0,-20,0],resolution_m=[20,20],
               sha256="test")
    monkeypatch.setattr(ws,"load_parent_hydraulic_conductivity_tif",lambda _: (np.ones((6,6)),geo))
    monkeypatch.setattr(ws,"read_sites",lambda *a:([],{}))
    def get_field(root,name,cell_size_m):
        assert cell_size_m == 5
        if name not in fields:
            raise FileNotFoundError("missing permeability source")
        return fields[name]
    monkeypatch.setattr(ws,"load_release25_raw_permeability_run",get_field)
    def register(parent,field,*args):
        if field[0,0] == 2:
            return dict(accepted=False,reason="ambiguous match")
        return dict(accepted=True,correlation=1.,rmse_log10=0.,
                    native_rc_to_parent_rc=np.eye(2).tolist(),parent_rc_offset=[0,0])
    monkeypatch.setattr(ws,"register_reference",register)
    out = tmp_path/"out"
    assert main(["--dataset-root",str(root),"--parent","parent.tif","--workbook",str(source),
                 "--output-dir",str(out)]) == 1
    with ZipFile(out/"workbook_mapping.zip") as bundle:
        report = json.loads(bundle.read("summary.json"))
        assert [(r["run"],r["status"],r["records"]) for r in report["runs"]] == [
            ("RUN_3","unavailable",None),("RUN_7","registered",0),("RUN_15","unavailable",None)]
        assert "RUN_3/workbook_matches.csv" not in bundle.namelist()
        assert "RUN_15/eligible_readings.csv" not in bundle.namelist()
        assert len(bundle.read("RUN_7/workbook_matches.csv").splitlines()) == 1
