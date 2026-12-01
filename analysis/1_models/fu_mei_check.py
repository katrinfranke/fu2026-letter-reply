"""Re-optimise MEIs on Fu et al.'s rebuilt models and compare them with the MEIs stored in their tables.

    python analysis/1_models/fu_mei_check.py [--neurons 28447-2-12:34 28447-2-12:85 26865-5-17:373 26865-5-17:390]

MEI recipe = modulation_base.MEI.make, mei_params 6 (fu2026_letter_reply.mouse.fu_model.FuEnsemble.mei). Neurons
(scan:unit_id): by default the four of the original check, which were the first two per scan by unit id
that were in Fu's MEI table and in the selection of the superseded retrained twin (``<scan>_step10``, cut from this
repository together with the column comparing that twin's MEI). Writes ``results/mouse/fu_mei_check.json`` and
``results/figs/fu_mei_check.png``.
"""
import argparse
import json
import time

import numpy as np

from fu2026_letter_reply.mouse.fu_model import FuEnsemble
from fu2026_letter_reply.paths import data, results

NEURONS = ("28447-2-12:34", "28447-2-12:85", "26865-5-17:373", "26865-5-17:390")


def corr(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--neurons", nargs="+", default=list(NEURONS), help="scan:unit_id")
    args = ap.parse_args()
    by_scan = {}
    for k in args.neurons:
        s, u = k.split(":")
        by_scan.setdefault(s, []).append(int(u))
    rows, panels = [], []
    for scan, units in by_scan.items():
        d = np.load(data("fu_original", f"{scan}_cnn.npz"))
        pick = [int(np.flatnonzero(d["unit_id"] == u)[0]) for u in units]
        ens = FuEnsemble(scan)
        for k in pick:
            nid, uid = int(d["neuron_id"][k]), int(d["unit_id"][k])
            t = time.time()
            mei, act = ens.mei(nid)
            stored = d["mei"][k]
            act_stored_recomputed = float(ens.respond(stored[None], [nid])[0, 0])
            row = dict(scan=scan, neuron_id=nid, unit_id=uid, seconds=round(time.time() - t, 1),
                       pixel_corr_new_vs_stored=corr(mei, stored),
                       max_abs_diff=float(np.abs(mei - stored).max()), rms_stored=float(stored.std()),
                       activation_new=act, activation_stored=float(d["mei_activation"][k]),
                       activation_stored_recomputed=act_stored_recomputed)
            rows.append(row)
            panels.append((row, stored, mei))
            print(json.dumps(row), flush=True)
    results("mouse", "fu_mei_check.json").write_text(json.dumps(rows, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(panels), 3, figsize=(7.5, 1.6 * len(panels)), squeeze=False)
    for r, (row, stored, mei) in enumerate(panels):
        diff = mei - stored
        v = max(np.abs(stored).max(), np.abs(mei).max())
        for c, (im, title) in enumerate([(stored, "stored (Fu table)"), (mei, "re-optimised"), (diff, "difference")]):
            ax[r, c].imshow(im, cmap="gray", vmin=-v, vmax=v)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(title, fontsize=9)
        ax[r, 0].set_ylabel(f"{row['scan']}\nu{row['unit_id']}", fontsize=8)
        ax[r, 1].set_xlabel(f"r={row['pixel_corr_new_vs_stored']:.4f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(results("figs", "fu_mei_check.png"), dpi=120)
    print("done", flush=True)


if __name__ == "__main__":
    main()
