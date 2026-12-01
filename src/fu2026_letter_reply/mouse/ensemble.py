"""Load trained runs and present them the way Fu et al.'s featurevis code expects."""

import json
import os

import torch
from torch import nn

from .model import build_model


class StaticnetInterface(nn.Module):
    """``model(x, readout_key, eye_pos=None, behavior=None)``, the staticnet call signature that
    ``featurevis.models.Ensemble`` (jiakunf/Fu_et_al_2026) uses. ``None`` disables shifter / modulator."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, readout_key, eye_pos=None, behavior=None):
        return self.model.fu_call(x, readout_key, eye_pos=eye_pos, behavior=behavior)


def load_run(scan_dir, name, n_neurons, device="cpu"):
    with open(os.path.join(scan_dir, name + ".json")) as f:
        rec = json.load(f)
    k = rec["data_key"]
    model = build_model(rec["core_cfg"], rec["readout_cfg"], {k: n_neurons}, {k: torch.zeros(n_neurons)},
                        {k: torch.zeros(2)})
    model.load_state_dict(torch.load(os.path.join(scan_dir, name + ".pt"), map_location=device))
    return model.to(device).eval(), rec


def selected_runs(scan_dir):
    """Run names of the selected configuration (all its seeds), from ``selection.json``."""
    with open(os.path.join(scan_dir, "selection.json")) as f:
        return json.load(f)["best"]["ensemble_runs"]


def load_ensemble(scan_dir, n_neurons, names=None, device="cuda"):
    names = names or selected_runs(scan_dir)
    loaded = [load_run(scan_dir, n, n_neurons, device=device) for n in names]
    models, recs = zip(*loaded)
    return list(models), list(recs)
