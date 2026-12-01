"""Size tuning of the simulated Model C'' neuron (J_TAG _n646) out to 51-deg radius (disks clipped by the canvas
height above 35 deg), for the matched display in the reply figure. Same recipe as null_pipeline.protocol
(RF from sparse noise, preferred grating in the window, max over 36 phases); the MEI-contrast amplitude is not stored,
so it is chosen on a grid to reproduce the stored 0-35 deg curve (null_gt_panel.json); match reported. CPU (slow).

    python analysis/5_null_models/sim_neuron_wide_tuning.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import null_pipeline as NP  # noqa: E402
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.size_tuning import PHASES_36, preferred_grating, size_tuning_curves  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.mouse import ground_truth as gtm  # noqa: E402
from fu2026_letter_reply.paths import inputs, models as weights, results  # noqa: E402
import null_gt_panel as NGP  # noqa: E402

I = 646
zc = np.load(weights("null_fu", "26865-5-17", "gauss_fac5") / "ground_truth.npz")
params = {k[len("param_"):]: zc[k] for k in zc.files if k.startswith("param_")}
fac_p = gtm.facilitation_weights(params, gtm.pool_population(), "patches")
m = gtm.GroundTruthTwin(zc["filters"], NGP.units(), "cpu", "elu1", zc["pool"], float(zc["pool_w"]), 0.0, fac_p, 1.0)
stored = np.asarray(json.loads(inputs("mouse", "null_gt_panel.json").read_text())["models"]["C''"][str(I)]["curve"], float)
R = NP.sparse_noise_responses(m, [I], dot_px=4)
rf = NP.fit_rf(NP.pool_map(R[I], 4, "abs"), G)
win = {I: stimuli.disk(G, *G.px_to_deg(round(rf["x"]), round(rf["y"]), px_origin=m.px_origin), NP.WINDOW_DEG / 2)}
radii = np.linspace(0, 51, 61)
best = None
for amp in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6):
    pg = preferred_grating(m, [I], NP.ORIS, NP.SFS, NP.PHASES, amp, windows=win)[I]
    c_st = size_tuning_curves(m, I, rf["x"], rf["y"], pg["ori"], pg["sf_cpd"], amp, NP.RADII, PHASES_36).max(1)
    nrm = lambda c: (c - c[0]) / (c.max() - c[0])  # noqa: E731
    err = float(np.max(np.abs(nrm(c_st) - nrm(stored))))
    print(f"amp {amp}: max |diff| normalised {err:.3f}", flush=True)
    if best is None or err < best[0]:
        best = (err, amp, pg)
err, amp, pg = best
wide = size_tuning_curves(m, I, rf["x"], rf["y"], pg["ori"], pg["sf_cpd"], amp, radii, PHASES_36).max(1)
out = dict(neuron=I, amp=amp, max_abs_diff_vs_stored=err, radii_deg=radii.tolist(), curve=wide.tolist(), rf=rf, grating=pg)
results("mouse", "sim_neuron_wide_tuning_n646.json").write_text(json.dumps(out, indent=1, default=float))
print("RUN DONE", amp, err)
