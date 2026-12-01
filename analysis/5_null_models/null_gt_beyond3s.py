"""Population values for panel j: Model C'' (patchy ring), all simulated neurons of
null_gt_panel.json, Fu et al.'s recipe on the simulated neuron (MEI, mask, facilitatory surround; as null_gt_examples.py
for one neuron), then the surround gray inside 3 sigma and inside the neuron's summation field (null_gt_panel.json),
both disks on the Gabor centre (as the example neuron in j); change of the response to the masked MEI (%).

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python analysis/5_null_models/null_gt_beyond3s.py

Writes results/mouse/null_gt_beyond3s.json (per neuron: whole, beyond_3sigma, beyond_field, field, three_sigma_diameter;
whole / beyond as stored in null_gt_panel.json for comparison) and null_gt_beyond3s.npz (MEI, mask, facilitatory per
neuron).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from null_gt_surrounds import GTObjective  # noqa: E402
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.mouse import ground_truth as gtm  # noqa: E402
from fu2026_letter_reply.mouse.mei_batched import batched_images  # noqa: E402
from fu2026_letter_reply.paths import inputs, models as weights, results  # noqa: E402

SCAN = "26865-5-17"


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)  # noqa: E731
    gt = json.loads(inputs("mouse", "null_gt_panel.json").read_text())
    idx, stored = gt["neurons"], gt["models"]["C''"]
    zc = np.load(weights("null_fu", SCAN, "gauss_fac5") / "ground_truth.npz")
    params = {k[len("param_"):]: zc[k] for k in zc.files if k.startswith("param_")}
    fac_p = gtm.facilitation_weights(params, gtm.pool_population(), "patches")
    m = gtm.GroundTruth(zc["filters"], "elu1", zc["pool"], float(zc["pool_w"]), 0.0, fac_p, 1.0).cuda().eval()
    log(f"Model C'', {len(idx)} neurons: optimizing MEIs and facilitatory surrounds")
    imgs = batched_images(None, None, idx, None, None, steps=("mei", "facilitatory"), objective=GTObjective(m, idx))
    log("optimized; responses")
    rows, arrays = {}, {}
    for j, i in enumerate(idx):
        o = imgs[j]
        x0, y0 = G.px_to_deg(float(params["x"][i]), float(params["y"][i]), px_origin=0.5)
        r3 = 3 * float(params["sigma"][i]) * G.deg_per_px
        fld = stored[str(i)]["field"]
        centre = o["mei"] * o["mei_mask"]
        s_ = o["facilitatory"] - centre
        st = [centre, o["facilitatory"], centre + s_ * (1 - stimuli.disk(G, x0, y0, r3))]
        st.append(centre + s_ * (1 - stimuli.disk(G, x0, y0, fld / 2)) if np.isfinite(fld) else np.full_like(centre, np.nan))
        with torch.no_grad():
            R = m(torch.tensor(np.stack(st), dtype=torch.float32, device="cuda")[:, None])[:, i].cpu().numpy()
        rows[str(i)] = dict(whole=float(100 * (R[1] / R[0] - 1)), beyond_3sigma=float(100 * (R[2] / R[0] - 1)),
                            beyond_field=float(100 * (R[3] / R[0] - 1)), field=fld, three_sigma_diameter=2 * r3,
                            stored_whole=stored[str(i)]["whole"], stored_beyond=stored[str(i)]["beyond"])
        arrays.update({f"{i}/mei": centre, f"{i}/mask": o["mei_mask"], f"{i}/facilitatory": o["facilitatory"]})
    med = lambda k: float(np.nanmedian([r[k] for r in rows.values()]))  # noqa: E731
    log(f"medians: whole {med('whole'):+.1f}% (stored {med('stored_whole'):+.1f}%), beyond 3 sigma {med('beyond_3sigma'):+.1f}%, "
        f"beyond field {med('beyond_field'):+.1f}% (stored, RF-protocol centre {med('stored_beyond'):+.1f}%)")
    np.savez_compressed(results("mouse", "null_gt_beyond3s.npz"), **arrays)
    results("mouse", "null_gt_beyond3s.json").write_text(json.dumps(dict(model="C''", neurons=idx, rows=rows), indent=1))
    log(f"-> {results('mouse', 'null_gt_beyond3s.json')}")


if __name__ == "__main__":
    main()
