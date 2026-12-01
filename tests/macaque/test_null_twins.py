"""The macaque null twins (models/null_macaque/model_a, trained with the earlier training code, members named
member_<k>.pth.tar) load through macaque.twin.stage_members and reproduce, on CPU, the changes stored in
results/null_macaque/model_a/reopt_slope.json (computed on the GPU)."""
import json

import numpy as np
import pytest

pytest.importorskip("dualneuron", reason="macaque environment (.venv-macaque) only")

from fu2026_letter_reply.macaque.ground_truth import GroundTruthTwin
from fu2026_letter_reply.macaque.twin import MacaqueTwin, load_v1, stage_members
from fu2026_letter_reply.paths import inputs, models

FIELDS = ["fac_original", "fac_reopt", "sup_original", "sup_reopt"]


def test_null_twin_loads_and_reproduces_stored_changes():
    gt, rz, rj = (models("null_macaque", "model_a", "ground_truth.npz"), inputs("null_macaque", "model_a", "reopt_slope.npz"),
                  inputs("null_macaque", "model_a", "reopt_slope.json"))
    if not (gt.exists() and rz.exists() and rj.exists()):
        pytest.skip("null_macaque model_a not available (FU26_DATA / FU26_BASELINE)")
    wd = models("null_macaque", "model_a", "trained", "v1", "convnext", "correlations.npy").parent
    z, S = np.load(gt), np.load(rz)
    stored = json.loads(rj.read_text())["neurons"]
    twin = MacaqueTwin(device="cpu", model=load_v1(device="cpu", weights_dir=stage_members(wd)))
    truth = GroundTruthTwin.from_npz(z, device="cpu")
    idx, imgs = [int(i) for i in S["index"][:3]], S["images"][:3]
    owner = np.repeat(np.arange(len(idx)), imgs.shape[1])
    for who, m in (("twin", twin), ("truth", truth)):
        R = m.respond(imgs.reshape(-1, *imgs.shape[2:]).astype(np.float32), idx)[np.arange(len(owner)), owner].reshape(len(idx), -1)
        res = 100 * (R[:, 1:] / R[:, :1] - 1)
        for n, i in enumerate(idx):
            for k, f in enumerate(FIELDS):
                assert abs(res[n, k] - stored[str(i)][f"{f}_{who}"]) < 5e-3
