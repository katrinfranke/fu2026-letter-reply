"""Fu et al.'s original mouse models (the paper's CNN ensembles), rebuilt from their own code.

Weights: ``models/fu_original/state_dicts/<scan>_<role>_seed<seed>.pt``, converted (scripts/mouse/convert_fu_weights.py) from the legacy DataJoint external blobs copied from the
``external-static`` store on dj-stor01; scripts/mouse/fetch_fu_originals.py lists them, MANIFEST.tsv). Configs:
``data/fu_original/<scan>.json``. Code: cajal/static-networks and atlab/attorch (the subsets vendored in
third_party/staticnet and third_party/attorch, MIT), the packages jiakunf/staticnet_mei builds its models from
(static_models/net_configs.py, ``CorePlusReadout.build_network``; ``Model.load_network``).

The ensemble call reproduces ``modulation_base.MEI.make``: the 4 seeds of the configuration (all > 1000),
eye position = the training mean, which is 0 because eye position was z-scored (``TrainStats.norm_eyepos``),
behaviour not passed, so the modulator is skipped. Inputs are z-scored images (the scan's training mean / SD,
identical to the Zenodo statistics); grey is 0.
"""
import json
import sys
from collections import OrderedDict

import numpy as np
import torch

import fu2026_letter_reply.mouse  # noqa: F401  (collections aliases, needed by attorch too)
from fu2026_letter_reply.paths import THIRD_PARTY, data, models

for _p in (THIRD_PARTY / "staticnet", THIRD_PARTY / "attorch"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from attorch.layers import Elu1  # noqa: E402
from staticnet import cores, modulators, readouts, shifters  # noqa: E402
from staticnet.base import CorePlusReadout2d  # noqa: E402

STATE_DICTS = models("fu_original", "state_dicts")
IMG_SHAPE = (1, 1, 36, 64)
CORES = {"gaussian_laplace": cores.GaussianLaplaceCore,
         "stacked_linear_gaussian_laplace": cores.StackedLinearGaussianLaplaceCore}
# staticnet_mei MEIParameters row 6 (the paper's MEIs)
MEI_PARAMS = dict(mei_seed=1234, num_initializations=1, contrast=0.05, step_size=10.0, num_iterations=1000,
                  blur_sigma=1.0)


def scan_meta(scan):
    return json.loads(data("fu_original", f"{scan}.json").read_text())


def read_state_dict(scan, role, seed):
    """State dict converted from the legacy blob by scripts/mouse/convert_fu_weights.py."""
    return torch.load(STATE_DICTS / f"{scan}_{role}_seed{seed}.pt", map_location="cpu", weights_only=True)["state_dict"]


def build_network(config, readout_key, n_neurons):
    c = dict(config["core"])
    core = CORES[c.pop("type")](input_channels=IMG_SHAPE[1], **c)
    ro = {k: v for k, v in config["readout"].items()}  # 'type' here is the pyramid filter (gauss5x5)
    in_shape = CorePlusReadout2d.get_readout_in_shape(core, IMG_SHAPE)
    neurons = OrderedDict([(readout_key, n_neurons)])
    readout = readouts.SpatialTransformerPyramid2dReadout(in_shape, neurons, **ro)
    s = {k: v for k, v in config["shifter"].items() if k != "type"}
    shifter = shifters.MLPShifter(neurons, input_features=2, **s)
    m = {k: v for k, v in config["modulator"].items() if k != "type"}
    modulator = modulators.MLPModulator(neurons, input_channels=3, **m)
    return CorePlusReadout2d(core, readout, nonlinearity=Elu1(), shifter=shifter, modulator=modulator)


def load_seed(scan, seed, role="cnn", device="cuda"):
    meta = scan_meta(scan)
    r = meta["roles"][role]
    sd = read_state_dict(scan, role, seed)
    n = sd[f"readout.{r['readout_key']}.grid"].shape[1]
    net = build_network(r["config"], r["readout_key"], n)
    missing = set(net.state_dict()) - set(sd)
    unexpected = set(sd) - set(net.state_dict())
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing {sorted(missing)}, unexpected {sorted(unexpected)}")
    net.load_state_dict(sd)
    return net.to(device).eval()


class FuEnsemble:
    """The paper's seed ensemble for one scan. ``__call__(x, idx)``: (B, 1, 36, 64) -> (B, len(idx))."""

    def __init__(self, scan, role="cnn", device="cuda"):
        meta = scan_meta(scan)
        self.scan, self.role, self.device = scan, role, device
        self.readout_key = meta["roles"][role]["readout_key"]
        self.seeds = sorted(int(p.stem.rsplit("_seed", 1)[1]) for p in STATE_DICTS.glob(f"{scan}_{role}_seed*.pt"))
        self.seeds = [s for s in self.seeds if s > 1000]  # MEI.make: all seeds > 1000 of the configuration
        if not self.seeds:
            raise FileNotFoundError(f"no converted weights for {scan} {role}; run scripts/mouse/convert_fu_weights.py")
        self.models = [load_seed(scan, s, role, device) for s in self.seeds]
        eye = meta["train_stats"]["mean_eyepos"] if not meta["train_stats"]["norm_eyepos"] else [0.0, 0.0]
        self.eye = torch.tensor(eye, dtype=torch.float32, device=device).unsqueeze(0)
        self.n_neurons = self.models[0].readout[self.readout_key].grid.shape[1]

    def responses(self, x, idx=slice(None)):
        eye = self.eye.expand(x.shape[0], -1)
        return torch.stack([m(x, self.readout_key, eye_pos=eye)[:, idx] for m in self.models]).mean(0)

    __call__ = responses

    def respond(self, images, idx=slice(None), batch=256):
        images = np.asarray(images, np.float32).reshape(-1, *IMG_SHAPE[1:])
        out = []
        with torch.no_grad():
            for i in range(0, len(images), batch):
                out.append(self.responses(torch.as_tensor(images[i:i + batch], device=self.device), idx).cpu())
        return torch.cat(out).numpy()

    def mei(self, neuron_id, **overrides):
        """Fu et al.'s MEI for one neuron, exactly as ``modulation_base.MEI.make`` (featurevis from
        jiakunf/Fu_et_al_2026). Returns (mei (36, 64), activation = last f evaluation, as stored)."""
        repo = THIRD_PARTY / "Fu_et_al_2026"
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        import scipy.signal
        import scipy.signal.windows
        if not hasattr(scipy.signal, "gaussian"):  # featurevis GaussianBlur; moved in SciPy >= 1.13 (as mouse/mei.py)
            scipy.signal.gaussian = scipy.signal.windows.gaussian
        import featurevis
        from featurevis import ops
        p = dict(MEI_PARAMS, **overrides)
        eye = self.eye

        def f(x):
            e = eye.expand(x.shape[0], -1)
            r = torch.stack([m(x, self.readout_key, eye_pos=e)[:, neuron_id] for m in self.models])
            return r.mean(0).mean(0)

        torch.manual_seed(p["mei_seed"])
        x0 = torch.randn((p["num_initializations"], 1, 36, 64), device=self.device) * float(p["contrast"])
        mei, fevals, _ = featurevis.gradient_ascent(
            f, x0, post_update=ops.ChangeStd(float(p["contrast"])),
            gradient_f=ops.GaussianBlur(float(p["blur_sigma"])) if p["blur_sigma"] else None,
            step_size=p["step_size"], num_iterations=p["num_iterations"], print_iters=10 ** 9)
        return mei.mean(0).squeeze().detach().cpu().numpy(), float(fevals[-1])
