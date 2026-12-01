"""Which field threshold leaves ~0% facilitation beyond the field in the simulated Model A neurons (no surround)?

    .venv/bin/python pipeline/mouse/null_threshold_sweep.py

Two rule families on the cached DoG/RoG fits of the MEI-contrast size-tuning curves (null_size_fits.json, written by the
original's null_plateau_rule.py, not ported: an input from the baseline results):
  pct    first size where the fitted, baseline-subtracted curve reaches p% of its maximum
  slope  first size after the steepest rise where the normalised fit's slope drops below s (fraction of the range per
         degree of diameter); summation_slope_test.criteria with s = 0.005 is "slope05"
Beyond-field facilitation is interpolated from the stored blanking profiles. Held-out scores only: the simulated
neuron on its own field, and the sibling twin (run_fu_null_sibling.sh) on the twin's field. Writes
results/mouse/null_threshold_sweep.json (the calibration of the slope rule's 0.1%/deg; Methods: "less strict criteria
... up to +3%"). CPU only. The original's figure null_threshold_sweep.png was cut.
"""
import argparse
import json

import numpy as np

from fu2026_letter_reply.common.fits import MODELS
from fu2026_letter_reply.mouse import GEOMETRY as G
from fu2026_letter_reply.paths import inputs, results

PCTS = np.array([90, 92, 94, 95, 96, 97, 97.5, 98, 98.5, 99, 99.25, 99.5, 99.75, 99.9])
SLOPES = np.array([0.02, 0.015, 0.01, 0.0075, 0.005, 0.004, 0.003, 0.002, 0.0015, 0.001, 0.0005])  # per deg
FINE_R = np.linspace(0, G.max_disk_radius_deg, 4001)
D = 2 * FINE_R


def norm_curve(f):
    y = MODELS[f["model"]](f["params"], FINE_R)
    return (y - y[0]) / (y.max() - y[0])


def field_pct(c, p):
    return D[int(np.argmax(c >= p / 100))]


def field_slope(c, s):
    g = np.gradient(c, D)
    i0 = int(np.argmax(g))
    below = np.where(g[i0:] < s)[0]
    return D[i0 + below[0]] if len(below) else D[-1]


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    fits = json.loads(inputs("mouse", "null_size_fits.json").read_text())
    d = json.loads(inputs("mouse", "distance_profile_null_all.json").read_text())
    rb = np.asarray(d["r_beyond"], float)
    sp = inputs("mouse", "distance_profile_null_all_sib.json")
    sib = json.loads(sp.read_text())["null"] if sp.exists() else None
    out = {}
    for fam, name in (("gauss", "A"), ("gauss_norm", "B")):
        v = d["null"][f"{fam}/facilitatory"]
        ids = [str(i) for i in v["neurons"]]
        # only held-out scores: the simulated neuron (its own field) and the sibling twin (the twin's field, as the
        # sibling CNN for Fu's model); the twin scoring its own stimuli is not shown
        sets = [(f"Model {name}, simulated neurons", "truth", np.array(v["per_neuron"]["truth"]["beyond"], float), np.array(v["srf_low_truth"], float))]
        if sib is not None:
            sets.append((f"Model {name}, sibling twin", "twin", np.array(sib[f"{fam}/facilitatory"]["per_neuron"]["sibling"]["beyond"], float),
                         np.array(v["srf_low"], float)))
        for lab, fitkey, prof, base in sets:
            C = [norm_curve(fits[f"{fam}/{fitkey}"][i]) for i in ids]
            o = {}
            for rule, grid, fn in (("pct", PCTS, field_pct), ("slope", SLOPES, field_slope)):
                rows = []
                for t in grid:
                    dia = np.array([fn(c, t) for c in C])
                    b = np.array([np.interp(q, rb, p) for q, p in zip(dia / base, prof)])
                    rows.append(dict(threshold=float(t), field_median=float(np.median(dia)), median=float(np.median(b)),
                                     mean=float(np.mean(b)), p95=float(np.percentile(b, 95)), above_1pct=float(np.mean(b > 1) * 100)))
                o[rule] = rows
            out[lab] = o
    results("mouse", "null_threshold_sweep.json").write_text(json.dumps(out, indent=1))

    for rule, unit in (("pct", "% of max"), ("slope", "%/deg")):
        print(f"\n{rule} rule: median beyond field % (95th pct) [field deg]")
        labs = list(out)
        print(f"{'threshold':>10s}" + "".join(f"{l:>32s}" for l in labs))
        for k in range(len(out[labs[0]][rule])):
            t = out[labs[0]][rule][k]["threshold"]
            ts = f"{t:g}" if rule == "pct" else f"{100 * t:g}"
            print(f"{ts:>10s}" + "".join(f"{out[l][rule][k]['median']:+7.2f} ({out[l][rule][k]['p95']:+5.2f}) [{out[l][rule][k]['field_median']:3.0f}]".rjust(32) for l in labs))


if __name__ == "__main__":
    main()
