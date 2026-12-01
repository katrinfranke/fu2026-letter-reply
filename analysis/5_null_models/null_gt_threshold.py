"""How the summation-field threshold sets the field and the facilitation left beyond it, on the simulated neurons
(ground truth, no twins; Figure 2).

    .venv/bin/python analysis/5_null_models/null_gt_threshold.py [--rates 0.02 0.05 0.1 0.2 0.5 1 2]

Models A, B, C (beta 1.2), C'' (beta 1) as null_gt_panel.py; 150 neurons. Per model: Fu et al.'s recipe on each simulated
neuron (MEI, Fu's mask, facilitatory surround; mei_batched.batched_images, deterministic, as null_gt_panel.py); per
threshold (--rates, % of the range per degree): the summation field from the neuron's stored MEI-contrast curve
(null_gt_panel.json; common.size_tuning.slope_field with that rate), the surround gray inside that field (disk on the
Gabor centre), scored on the simulated neuron. Writes results/mouse/null_gt_threshold.json. GPU.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from null_gt_panel import SCAN, units  # noqa: E402
from null_gt_surrounds import GTObjective  # noqa: E402
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.size_tuning import slope_field  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.mouse import ground_truth as gtm  # noqa: E402
from fu2026_letter_reply.mouse.mei_batched import batched_images  # noqa: E402
from fu2026_letter_reply.paths import inputs, models as weights, results  # noqa: E402

RADII = np.linspace(0, 35, 41)
KEYS = {"A": "A", "B": "B", "C": "C (β 1.2)", "C''": "C''"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
    args = ap.parse_args()
    gt = json.loads(inputs("mouse", "null_gt_panel.json").read_text())
    idx = gt["neurons"]
    u = units()
    zc = np.load(weights("null_fu", SCAN, "gauss_fac5") / "ground_truth.npz")
    params = {k[len("param_"):]: zc[k] for k in zc.files if k.startswith("param_")}
    pool, w = zc["pool"], float(zc["pool_w"])
    fac_p = gtm.facilitation_weights(params, gtm.pool_population(), "patches")
    mk = lambda *a: gtm.GroundTruth(zc["filters"], "elu1", *a).cuda().eval()  # noqa: E731
    models = {"A": mk(), "B": mk(pool, w, 0.0), "C": mk(pool, w, 0.0, zc["fac"], 1.2), "C''": mk(pool, w, 0.0, fac_p, 1.0)}
    out = dict(rates_pct_per_deg=args.rates, neurons=idx, models={})
    for name, m in models.items():
        o = batched_images(None, None, idx, None, None, steps=("mei", "facilitatory"), objective=GTObjective(m, idx))
        rows = {}
        for j, i in enumerate(idx):
            rec = gt["models"][KEYS[name]][str(i)]
            sig = float(zc["param_sigma"][i] * G.deg_per_px)
            x0, y0 = G.px_to_deg(float(zc["param_x"][i]), float(zc["param_y"][i]), px_origin=0.5)
            centre = o[j]["mei"] * o[j]["mei_mask"]
            sur = o[j]["facilitatory"] - centre
            fields = [slope_field(RADII, rec["curve"], G.max_disk_radius_deg, rate=r / 100)["diameter"] for r in args.rates]
            imgs = [centre, o[j]["facilitatory"]] + [centre + sur * (1 - stimuli.disk(G, x0, y0, f / 2)) for f in fields]
            with torch.no_grad():
                R = m(torch.tensor(np.stack(imgs), dtype=torch.float32, device="cuda")[:, None])[:, i].cpu().numpy()
            rows[str(i)] = dict(sigma=sig, field_radius_sigma=[f / 2 / sig for f in fields], whole=float(100 * (R[1] / R[0] - 1)),
                                beyond=[float(100 * (r_ / R[0] - 1)) for r_ in R[2:]])
        out["models"][name] = rows
        v = list(rows.values())
        print(name, "field/sigma", np.round(np.median([r["field_radius_sigma"] for r in v], 0), 2),
              "beyond %", np.round(np.median([r["beyond"] for r in v], 0), 2), flush=True)
        torch.cuda.empty_cache()
    results("mouse", "null_gt_threshold.json").write_text(json.dumps(out))
    print("->", results("mouse", "null_gt_threshold.json"))


if __name__ == "__main__":
    main()
