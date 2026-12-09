"""Two released DaRUS-5081 DDU-Net stages in the native-grid LGCNN pipeline."""
from pathlib import Path

import torch
import yaml

from ._ddunet5081.ddu_net import MultiGPU_UNet_with_comm
from .release25_runtime import Release25ModelBundle, Release25Normalizer

P = "Liquid Pressure [Pa]"
K = "Permeability X [m^2]"
I = "Material ID"
X = "Liquid X-Velocity [m_per_y]"
Y = "Liquid Y-Velocity [m_per_y]"
CENTER = "Streamlines Faded [-]"
OUTER = "Streamlines Faded Outer [-]"
T = "Temperature [C]"
PKI = (P, K, I)
STAGE3 = (I, X, Y, CENTER, K, OUTER)


class NativeDDUNet(torch.nn.Module):
    """Use the authors' exact split, communication and stitching implementation."""

    def __init__(self, settings, weights, device):
        super().__init__()
        self.network = MultiGPU_UNet_with_comm(settings, devices=[str(device)])
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        for blocks, key in ((self.network.encoders, "encoder_state_dict"),
                            (self.network.decoders, "decoder_state_dict")):
            [state] = saved[key]
            for block in blocks:
                block.load_state_dict(state, strict=True)
        self.network.communication_network.load_state_dict(saved["communication_network_state_dict"], strict=True)

    def forward(self, image):
        if image.shape[-2:] != (2560, 2560):
            raise ValueError("The 5081 integration uses the native 2560 by 2560 training grid")
        return self.network(self.network._split_concatenated_tensor(image))


def load_bundle(directory, normalizations, role, device):
    first = role == "cnn1"
    stage = "step1" if first else "step3"
    directory = Path(directory)
    settings = yaml.safe_load((directory / "settings.yaml").read_text())
    info = yaml.safe_load((Path(normalizations) / f"{stage}.yaml").read_text())
    for section, order in (("Inputs", PKI if first else STAGE3), ("Labels", (X, Y) if first else (T,))):
        if {name: details["index"] for name, details in info[section].items()} != dict(zip(order, range(len(order)))):
            raise ValueError(f"{stage} {section} channel order differs from the publication")
    data = settings["data"]
    if (data["scenario"] != stage or data["include_pressure"] != (not first)
            or data["subdomains_dist"] != [2, 2] or data["patch_size"] != 2560
            or settings["model"]["UNet"]["num_channels"] != (2 if first else 6)):
        raise ValueError(f"Unexpected checkpoint settings for {stage}")
    if first:
        # The published dataloader drops pressure *after* reading the prepared PKI tensor.
        info = {**info, "Inputs": {k: {**info["Inputs"][k], "index": idx} for idx, k in enumerate((K, I))}}
    device = torch.device(device)
    weights = directory / "unet.pth"
    model = NativeDDUNet(settings, weights, device).eval()
    return Release25ModelBundle(role, directory, weights, info, settings, "ki" if first else "ixydkc",
                                model, Release25Normalizer(info), device)
