"""The stronger Model B null (more suppression than the calibrated Model B, but not extreme): the
choice of the pool scale and the summary the letter reads (stage L).

    python analysis/5_null_models/null_strongb_summary.py --choose [--target-si 0.25]   # prints the scale, e.g. 2
    python analysis/5_null_models/null_strongb_summary.py --tag gauss_norm_x2

--choose: from null_calibrate_b.json, the pool-weight scale whose simulated neurons' median SI at 100% is closest to
--target-si (0.25; Fu's neurons with SI >= 0.1 have median 0.29, all neurons 0.12, 75th percentile 0.30); writes
results/mouse/null_strongb_choice.json and prints the scale (the tag is then gauss_norm_x<scale>).
--tag: after training and the null pipeline on that tag and the slope-field blanking profile
(distance_profile.py ... --out distance_profile_null_strongb_sib): fields, SI at 100% on the simulated neurons and on the
twin, and the facilitation beyond the field (R = 1) on simulated neurons, twin and held-out sibling; writes
results/mouse/null_strongb_summary.json.

Both steps were inline Python in the original driver (scripts/run_fu_null_strongb.sh); the code is unchanged.
"""
import argparse
import json

import numpy as np

from fu2026_letter_reply.common.size_tuning import suppression_index
from fu2026_letter_reply.mouse import GEOMETRY as G
from fu2026_letter_reply.mouse.null import null_input
from fu2026_letter_reply.paths import inputs, results


def choose(t):
    d = json.loads(inputs("mouse", "null_calibrate_b.json").read_text())["scales"]
    k = min(d, key=lambda s: abs(d[s]["si_100"]["median"] - t))
    results("mouse", "null_strongb_choice.json").write_text(json.dumps(dict(target_si=t, scale=float(k), calibration=d[k]), indent=1))
    print(f"{float(k):g}")


def summary(tag):
    d = json.loads(inputs("mouse", "distance_profile_null_strongb_sib.json").read_text())["null"][f"{tag}/facilitatory"]
    P = json.loads(null_input("26865-5-17", tag, "null_pipeline.json").read_text())["neurons"]
    rb = np.array(json.loads(inputs("mouse", "distance_profile_null_strongb_sib.json").read_text())["r_beyond"])
    k = int(np.argmin(abs(rb - 1)))
    out = dict(tag=tag, field_truth=float(np.median(d["srf_low_truth"])), field_twin=float(np.median(d["srf_low"])))
    for who in ("truth", "twin"):
        si = [suppression_index(np.linspace(0, 35, 41), v[f"protocol_{who}"]["size_tuning"]["100"]["curve"], G.max_disk_radius_deg)
              for v in P.values() if f"protocol_{who}" in v]
        out[f"si100_{who}"] = dict(median=float(np.median(si)), q90=float(np.percentile(si, 90)), share_ge_0p1=float(np.mean(np.array(si) >= 0.1)))
    for w in ("truth", "twin", "sibling"):
        b = np.array(d["per_neuron"][w]["beyond"], float)
        out[w] = dict(full=float(np.median(b[:, 0])), beyond=float(np.median(b[:, k])), beyond_p95=float(np.percentile(b[:, k], 95)))
    results("mouse", "null_strongb_summary.json").write_text(json.dumps(out, indent=1))
    print("SUMMARY", json.dumps(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--choose", action="store_true")
    g.add_argument("--tag")
    ap.add_argument("--target-si", type=float, default=0.25)
    args = ap.parse_args()
    choose(args.target_si) if args.choose else summary(args.tag)


if __name__ == "__main__":
    main()
