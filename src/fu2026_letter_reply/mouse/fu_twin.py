"""Fu et al.'s original mouse ensemble behind the shared twin interface (fu2026_letter_reply.common.twin).

Same geometry and input units as ``MouseTwin`` (the scan's z-scoring; grey is 0). Model state as in Fu et al.'s
MEI and surround tables (``modulation_base.MEI.make``): the 4-seed ensemble, eye position at the training mean
(0 after z-scoring), no behaviour, so the modulator is off. Only the neurons asked for are read out
(``mei_batched.subset_model``; Fu's readout has the same grid / features / bias fields as ours).

``optimize_surrounds`` is our batched version of Fu's surround recipe (``mei_batched.optimize_surrounds``, tested
exact against the per-neuron functions); on Fu's model it reproduces their stored surrounds
(tests/mouse/test_fu_twin.py).

``role='sibling'``: the held-out evaluator, the scan's other gamma_hidden-0.1 CNN configuration (gamma_input 50 vs
100), same data, 4 seeds, never used for MEIs or surrounds (datasets ending in ``_sib``).

``role='seedsib'``: the seed sibling (main held-out evaluator): the paper configuration trained on the
same data with four new seeds (scripts/mouse/train_fu_seeds.py, models/fu_seedsib/<scan>/; datasets ending in
``_seedsib``). Differs from the paper ensemble only in the seed.

``model_dir`` / ``n_neurons``: a Fu-architecture ensemble trained on other responses to the scan's images (the
null-model twins of ``scripts/mouse/null_train.py --arch fu``, models/null_fu/<scan>/<tag>/), in the same state.
"""
import json

import h5py
import numpy as np
import torch

from fu2026_letter_reply.common.twin import Twin
from fu2026_letter_reply.common.units import InputUnits
from fu2026_letter_reply.mouse import GEOMETRY
from fu2026_letter_reply.mouse.data import unit_ids
from fu2026_letter_reply.mouse.fu_model import FuEnsemble, build_network
from fu2026_letter_reply.mouse.mei import MEI_PARAMS, SURROUND_PARAMS
from fu2026_letter_reply.mouse.mei_batched import subset_model
from fu2026_letter_reply.paths import mouse_scan_file


def seedsib_validation(scan, write=False):
    """The seed sibling's validation.json (validate_fu_seeds.py). Written next to the weights when they were retrained
    here (FU26_ROOT/models/fu_seedsib/<scan>), else under FU26_ROOT/results/mouse/fu_seedsib/<scan> (FU26_DATA is
    read-only, and an FU26_ROOT model folder without weights would hide the FU26_DATA one from ``paths.models``). Read:
    the first that exists of those two, then FU26_DATA/models/fu_seedsib/<scan> (the original run)."""
    from fu2026_letter_reply.paths import DATA, ROOT, inputs, results
    retrained = ROOT / "models" / "fu_seedsib" / scan
    if write:
        return retrained / "validation.json" if (retrained / "selection.json").exists() else \
            results("mouse", "fu_seedsib", scan, "validation.json")
    for p in (retrained / "validation.json", inputs("mouse", "fu_seedsib", scan, "validation.json"),
              DATA / "models" / "fu_seedsib" / scan / "validation.json"):
        if p.exists():
            return p
    return p


class FuNet(torch.nn.Module):
    """One of Fu's networks with the call ``mei_batched`` expects; ``behavior`` is ignored (modulator off)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    @property
    def readout(self):
        return self.net.readout

    @property
    def modulator(self):
        return self.net.modulator

    def fu_call(self, x, data_key, eye_pos=None, behavior=None):
        return self.net(x, data_key, eye_pos=eye_pos)

    def forward(self, images, data_key=None, behavior=None, pupil_center=None):
        """Prediction with the trial's eye position and behaviour (shifter and modulator on), as in training and
        in Fu et al.'s evaluation; used for test metrics (mouse.train.predict)."""
        return self.net(images, data_key, eye_pos=pupil_center, behavior=behavior)


class FuTwin(Twin):
    species = "mouse"
    geometry = GEOMETRY
    px_origin = 0.5

    def __init__(self, scan, device="cuda", model_dir=None, n_neurons=None, role="cnn"):
        self.scan, self.device = scan, device
        if role == "seedsib":
            from fu2026_letter_reply.paths import models
            model_dir = models("fu_seedsib", scan)
        path = mouse_scan_file(scan)
        with h5py.File(path, "r") as f:
            mean, std = float(f["statistics/images/all/mean"][()]), float(f["statistics/images/all/std"][()])
        self.units = InputUnits.from_normalisation(mean, std)
        if model_dir is None:
            self.unit_ids = unit_ids(path)  # Fu's neuron_id is the index into this (checked for all nine scans)
            ens = FuEnsemble(scan, role=role, device=device)
            self.seeds, self.data_key = ens.seeds, ens.readout_key
            nets = ens.models
            self.n_neurons = ens.n_neurons
            assert self.n_neurons == len(self.unit_ids)
        else:
            sel = json.loads((model_dir / "selection.json").read_text())
            assert sel.get("arch") == "fu", f"{model_dir} is not a Fu-architecture ensemble"
            self.data_key, self.n_neurons = sel["data_key"], n_neurons or sel["n_neurons"]
            self.unit_ids = np.arange(self.n_neurons)
            self.seeds = sel["best"]["all_seeds"]
            nets = []
            for run in sel["best"]["ensemble_runs"]:
                net = build_network(sel["fu_config"], self.data_key, self.n_neurons)
                net.load_state_dict(torch.load(model_dir / f"{run}.pt", map_location="cpu", weights_only=True))
                nets.append(net.to(device).eval())
        self.models = [FuNet(m).eval() for m in nets]
        self.eye = torch.zeros(1, 2, device=device)  # training mean of the z-scored eye position (Fu: norm_eyepos)
        self.beh = torch.zeros(1, 3, device=device)  # placeholder for mei_batched; FuNet ignores it
        self._subsets = {}

    def _subset(self, idx):
        key = tuple(int(i) for i in idx)
        if key not in self._subsets:
            if len(self._subsets) > 8:
                self._subsets.clear()
            self._subsets[key] = [subset_model(m, self.data_key, list(key)) for m in self.models]
        return self._subsets[key]

    def responses(self, x, idx):
        eye = self.eye.expand(x.shape[0], -1)
        return torch.stack([m.fu_call(x, self.data_key, eye_pos=eye) for m in self._subset(idx)]).mean(0)

    def optimize_surrounds(self, idxs, meis, masks, allowed=None, objective="max", norm="allowed"):
        from fu2026_letter_reply.mouse.mei_batched import optimize_surrounds
        return optimize_surrounds(self.models, self.data_key, list(idxs), meis, masks, self.eye, self.beh,
                                  allowed=allowed, objective=objective, mei_params=MEI_PARAMS,
                                  sur_params=SURROUND_PARAMS, norm=norm)
