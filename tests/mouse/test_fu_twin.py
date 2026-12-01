"""FuTwin reproduces Fu et al.'s stored responses and surrounds (needs CUDA and the converted Fu weights).

    .venv-mouse/bin/python -m pytest tests/mouse/test_fu_twin.py

Uses scan 26865-5-17 and the four example neurons of scripts/mouse/fu_mei_check.py / fu_surround_check.py
(two of them on 26865). Weights: models/fu_original/state_dicts (scripts/mouse/convert_fu_weights.py).
"""
import numpy as np
import pytest
import torch

from fu2026_letter_reply.paths import data, models

SCAN = "26865-5-17"
HAVE = torch.cuda.is_available() and models("fu_original", "state_dicts", f"{SCAN}_cnn_seed1009.pt").exists()
pytestmark = pytest.mark.skipif(not HAVE, reason="needs CUDA and converted Fu weights")


@pytest.fixture(scope="module")
def setup():
    from fu2026_letter_reply.mouse.fu_twin import FuTwin
    return FuTwin(SCAN), dict(np.load(data("fu_original", f"{SCAN}_cnn.npz")))


def test_stored_activations(setup):
    twin, d = setup
    idx = list(d["neuron_id"])
    for img, act in (("mei", "mei_activation"), ("facilitatory", "facilitatory_activation"),
                     ("suppressive", "suppressive_activation")):
        r = np.diag(twin.respond(d[img], idx))
        np.testing.assert_allclose(r, d[act], rtol=1e-3)


def test_batched_surrounds_match_stored(setup):
    twin, d = setup
    rows = [k for k in range(len(d["unit_id"])) if int(d["unit_id"][k]) in (373, 390)]
    idx = [int(d["neuron_id"][k]) for k in rows]
    for kind, objective in (("facilitatory", "max"), ("suppressive", "min")):
        comp, resp = twin.optimize_surrounds(idx, d["mei"][rows], d["mei_mask"][rows], objective=objective)
        for c, k in zip(comp, rows):
            assert np.corrcoef(c.ravel(), d[kind][k].ravel())[0, 1] > 0.999
        np.testing.assert_allclose(resp, d[f"{kind}_activation"][rows], rtol=2e-3)


def test_contrast_matched_matches_fu_normmei(setup):
    from fu2026_letter_reply.mouse.mei_batched import contrast_matched_meis
    twin, d = setup
    rows = [k for k in range(len(d["unit_id"])) if int(d["unit_id"][k]) in (373, 390)]
    idx = [int(d["neuron_id"][k]) for k in rows]
    imgs, acts = contrast_matched_meis(twin.models, twin.data_key, idx, twin.eye, twin.beh,
                                       [d["facilitatory"][k] for k in rows])
    for im, k in zip(imgs, rows):
        assert np.corrcoef(im.ravel(), d["norm_mei"][k].ravel())[0, 1] > 0.999
    np.testing.assert_allclose(acts, d["norm_mei_activation"][rows], rtol=2e-3)
