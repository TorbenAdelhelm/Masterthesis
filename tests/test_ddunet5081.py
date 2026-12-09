from unittest.mock import patch

import pytest
import torch
import yaml

from subsurface_uq.surrogates import ddunet5081 as dd
from subsurface_uq.experiments.prepare_ddunet5081 import channel_stats


@pytest.mark.parametrize("role, stage, inputs, labels, code", [
    ("cnn1", "step1", dd.PKI, (dd.X, dd.Y), "ki"),
    ("cnn2", "step3", dd.STAGE3, (dd.T,), "ixydkc"),
])
def test_exported_network_channel_contract(tmp_path, role, stage, inputs, labels, code):
    bounds = {k: (1., 3.) for k in (*inputs, *labels)}
    info = {"Inputs": channel_stats(inputs, bounds), "Labels": channel_stats(labels, bounds)}
    settings = {"model": {"UNet": {"num_channels": len(code)}},
                "data": {"scenario": stage, "include_pressure": stage == "step3",
                         "subdomains_dist": [2, 2], "patch_size": 2560}}
    (tmp_path / "settings.yaml").write_text(yaml.safe_dump(settings))
    meta = tmp_path / f"{stage}.yaml"
    meta.write_text(yaml.safe_dump(info))
    with patch.object(dd, "NativeDDUNet", return_value=torch.nn.Identity()):
        bundle = dd.load_bundle(tmp_path, tmp_path, role, "cpu")
        assert bundle.input_code == code
        channels = bundle.info["Inputs"]
        assert sorted(channels, key=lambda k: channels[k]["index"]) == list((dd.K, dd.I) if stage == "step1" else dd.STAGE3)
        info["Inputs"][dd.K]["index"] = 99
        meta.write_text(yaml.safe_dump(info))
        with pytest.raises(ValueError, match="channel order"):
            dd.load_bundle(tmp_path, tmp_path, role, "cpu")
