from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from subsurface_uq.surrogates import frozen_temperature as frozen


def _assets(tmp_path):
    for role in ("cnn1","cnn3"):
        directory=tmp_path/role
        directory.mkdir()
        for name in ("model.pt","info.yaml","HPS_options.yaml"):
            (directory/name).write_bytes(b"fixed checkpoint asset")
    (tmp_path/"upstream").mkdir()
    (tmp_path/"upstream/model.py").write_text("# upstream code\n")
    (tmp_path/"prepared/Inputs").mkdir(parents=True)
    (tmp_path/"prepared/Inputs/RUN_2.pt").write_bytes(b"fixed pressure/source/material")
    (tmp_path/"prepared/info.yaml").write_text(yaml.safe_dump({"CellsNumber":[8,8],"CellsSize":[5.,5.]}))
    config={"release25":{"repo":"upstream","cnn1_dir":"cnn1","cnn2_dir":"cnn3",
        "prepared_pki_dir":"prepared","fixed_run_id":"RUN_2","cell_size_m":5.,
        "background_temperature":10.6,"random_k":False},
        "qoi":{"receptors":[[1,1]],"mean_anomaly_roi":[0,3,0,3]},
        "streamlines":{"mode":"bounded","method":"RK45"},
        "grf":{"obsolete":"this study supplies its own declared law"}}
    source=tmp_path/"model.yaml"
    source.write_text(yaml.safe_dump(config))
    return source,config


@pytest.mark.parametrize("random_k", [False, True])
def test_frozen_loader_uses_actual_declared_assets_and_native_grid(tmp_path,monkeypatch,random_k):
    source,config=_assets(tmp_path)
    config["release25"]["random_k"]=random_k
    source.write_text(yaml.safe_dump(config))
    settings={}
    bundle=SimpleNamespace(info={"Inputs":{"Permeability":{"min":1e-12,"max":1e-8}}})
    class Adapter:
        cnn1=cnn2=bundle
        def predict(self,permeability,fixed):
            assert fixed=="fixed context"
            return {"temperature":torch.full((1,4,4),11.),"velocity":torch.zeros(2,6,6)}
    def runtime(**kwargs):
        settings.update(kwargs)
        return SimpleNamespace(adapter=Adapter(),scenario=SimpleNamespace(shape=(8,8),fixed="fixed context"))
    monkeypatch.setattr(frozen.Release25Runtime,"from_paths",runtime)
    monkeypatch.setattr(frozen,"configure_release25_streamlines",lambda *args,**kwargs:None)
    model=frozen.load_frozen_temperature_model(source,torch_threads=1)
    assert settings["random_k"] is random_k
    overridden = frozen.load_frozen_temperature_model(source, torch_threads=1, scenario_random_k=not random_k)
    assert settings["random_k"] is (not random_k)
    assert overridden.metadata["release25"]["random_k"] is (not random_k)
    assert settings["run_id"]=="RUN_2"
    assert settings["prepared_pki_dir"]==tmp_path/"prepared"
    assert len(model.metadata["files_sha256"])==10
    field=np.full((8,8),1e-10)
    field[0,0]=1e-7
    assert model.predict_temperature(field).shape==(4,4)
    diagnostic=model.normalization_diagnostics(field)
    assert diagnostic["cnn1"]["fraction_above"]==1/64
    assert diagnostic["cnn3"]["fraction_above"]==0
    with pytest.raises(ValueError,match="grid"):
        model.predict_temperature(field[:7])


def test_selected_run_expands_prepared_path_and_reaches_runtime(tmp_path,monkeypatch):
    source,config=_assets(tmp_path)
    directory=tmp_path/'cases/RUN_4/prepared_pki'
    (directory/'Inputs').mkdir(parents=True)
    (directory/'Inputs/RUN_4.pt').write_bytes(b'matching RUN_4 context')
    (directory/'info.yaml').write_text(yaml.safe_dump({'CellsNumber':[8,8],'CellsSize':[5.,5.],
        'reference_pilot_fixed_run':'RUN_4'}))
    config['release25']['prepared_pki_dir']='cases/{reference_id}/prepared_pki'
    source.write_text(yaml.safe_dump(config))
    settings={};bundle=SimpleNamespace(info={'Inputs':{'Permeability':{'min':1e-12,'max':1e-8}}})
    def runtime(**kwargs):
        settings.update(kwargs)
        return SimpleNamespace(adapter=SimpleNamespace(cnn1=bundle,cnn2=bundle),
                               scenario=SimpleNamespace(shape=(8,8),fixed='RUN_4'))
    monkeypatch.setattr(frozen.Release25Runtime,'from_paths',runtime)
    monkeypatch.setattr(frozen,'configure_release25_streamlines',lambda *a,**kw:None)
    model=frozen.load_frozen_temperature_model(source,torch_threads=1,reference_id='RUN_4')
    assert settings['run_id']=='RUN_4' and settings['prepared_pki_dir']==directory
    assert model.metadata['fixed_run_id']=='RUN_4'
    assert model.surrogate.fixed_inputs=='RUN_4'


@pytest.mark.parametrize('selected', ['cpu', 'cuda:0'])
def test_auto_device_reaches_both_runtime_and_permeability_tensor_wrapper(tmp_path,monkeypatch,selected):
    source,config=_assets(tmp_path)
    config['release25']['device']='auto';source.write_text(yaml.safe_dump(config))
    record={'requested':'auto','selected':selected,'gpu':None,'reason':'test selection'}
    monkeypatch.setattr(frozen,'select_inference_device',lambda requested:record if requested=='auto' else pytest.fail('wrong device request'))
    monkeypatch.setattr(frozen,'configure_inference_numerics',lambda actual:{'selected':actual,'dtype':'float32'})
    bundle=SimpleNamespace(info={'Inputs':{'Permeability':{'min':1e-12,'max':1e-8}}})
    received={}
    def runtime(**kwargs):
        received.update(kwargs)
        return SimpleNamespace(adapter=SimpleNamespace(cnn1=bundle,cnn2=bundle),
                               scenario=SimpleNamespace(shape=(8,8),fixed='fixed'))
    monkeypatch.setattr(frozen.Release25Runtime,'from_paths',runtime)
    monkeypatch.setattr(frozen,'configure_release25_streamlines',lambda *a,**kw:None)
    model=frozen.load_frozen_temperature_model(source,torch_threads=1)
    assert received['device']==selected
    assert model.surrogate.device==selected
    assert model.metadata['inference_device']==record
    assert model.metadata['inference_numerics']['selected']==selected
    assert model.metadata['release25']['device']=='auto'


@pytest.mark.parametrize("section,key,value,reason",[
    ("release25","random_k","false","random_k"),
    ("release25","cell_size_m",20.,"native 5"),
    ("release25","fixed_run_id","../RUN_2","RUN name"),
    ("qoi","receptors",[[True,1]],"integer"),
    ("qoi","receptors",[[1,1],[1,1]],"distinct"),
    ("qoi","mean_anomaly_roi",[0,0,1,3],"positive extent"),
    ("streamlines","mode","changed","unsupported"),
])
def test_frozen_loader_rejects_inconsistent_context_before_model_load(tmp_path,monkeypatch,section,key,value,reason):
    source,config=_assets(tmp_path)
    config[section][key]=value
    source.write_text(yaml.safe_dump(config))
    def forbidden(**kwargs):
        pytest.fail("model loading should not happen for an invalid context")
    monkeypatch.setattr(frozen.Release25Runtime,"from_paths",forbidden)
    with pytest.raises(ValueError,match=reason):
        frozen.load_frozen_temperature_model(source)


def test_prescribed_context_never_opens_prepared_fields(tmp_path, monkeypatch):
    source, cfg = _assets(tmp_path)
    cfg["release25"]["prepared_pki_dir"] = "missing-historical-folder"
    source.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(frozen.Release25Runtime, "from_paths", lambda **kw: pytest.fail("historical map accessed"))
    bundle=SimpleNamespace(info={"Inputs":{"Permeability":{"min":1e-12,"max":1e-8}}})
    monkeypatch.setattr(frozen,"load_standard_release25_model",lambda *a,**kw:bundle)
    monkeypatch.setattr(frozen,"Release25RuntimeAdapter",lambda *a,**kw:SimpleNamespace(cnn1=bundle,cnn2=bundle))
    monkeypatch.setattr(frozen,"configure_release25_streamlines",lambda *a,**kw:None)
    conditions=dict(source="fixture prescription",pressure_at_00_pa=700000.,gradient_rc_pa_per_m=[-2.,1.],
                    pump_cells_rc=[[3,4]])
    m=frozen.load_frozen_temperature_model(source,reference_id="SITE_1",scenario_shape=(8,8),operating_conditions=conditions)
    fixed=m.surrogate.fixed_inputs
    assert fixed.pressure[2,1]==699985.
    assert fixed.material_id[3,4]==2 and fixed.material_id[0,0]==1
    assert "prepared_pki_dir" not in m.metadata["paths"] and m.metadata["fixed_run_id"]=="SITE_1"
