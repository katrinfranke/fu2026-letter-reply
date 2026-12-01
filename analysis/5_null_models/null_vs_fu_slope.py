"""Fu's twins against the null models under the final summation-field rule (slope < 0.1%/deg).

    .venv/bin/python analysis/5_null_models/null_vs_fu_slope.py

Facilitatory surround, gray inside R x field, held-out scores only:
  Fu's twins     nine scans, top-75% set, scored on their sibling: --stem distance_profile_top75_slope_seedsib (the seed
                 sibling, main; default) or distance_profile_top75_slope (configuration sibling); the
                 close-centre subset (RF-to-MEI centre offset < 0.1 x field, surround_outside_gsf.json) as well
  null, truth    the simulated Model A / B neurons in their own slope field (same files, 26865-5-17)
  null, sibling  the null twins' stimuli on the held-out null sibling in the twin's slope field (common.size_tuning
                 .slope_field on the twin's stored curve, as stored in distance_profile_top75_slope_26865-5-17.json),
                 interpolated from the sibling profiles of distance_profile_null_all_sib.json (run_fu_null_sibling.sh)
Prints medians, IQR, 95th percentiles and the share of Fu's neurons above each null's 95th percentile, at R = 1, 1.25,
1.5 and 2. Writes results/mouse/null_vs_fu_slope[_cfgsib].json. CPU only.

Inputs from the other mouse stages (G: distance_profile.py on the main sets, surround_outside_gsf.json) and from the
calibration profiles of analysis/5_null_models/run.sh (distance_profile_null_all_sib.json); distance_profile_top75_slope_26865-5-17.json
is the configuration-sibling profile of 26865-5-17 with the null models (stage G, original run_fu_slope.sh).
"""
import json

import numpy as np

from fu2026_letter_reply.paths import inputs, results

SCANS = ("26426-11-19", "26614-4-11", "26614-7-12", "26726-1-13", "26865-5-17", "26872-7-18", "28340-2-18",
         "28447-2-12", "28543-3-18")
RS = (1.0, 1.25, 1.5, 2.0)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="distance_profile_top75_slope_seedsib")
    args = ap.parse_args()
    paper, sib, per_scan, null_truth, close = [], [], {}, {}, []
    for s in SCANS:
        d = json.loads(inputs("mouse", f"{args.stem}_{s}.json").read_text())
        og = json.loads(inputs("mouse", f"{s}_fu_top75_n150_slope_mrf_gsf", "surround_outside_gsf.json").read_text())["neurons"]
        close += [og[u]["rf_to_mei_centre_deg"] < 0.1 * d["srf_low"][i] if u in og else False for i, u in enumerate(d["neurons"])]
        rb = np.asarray(d["r_beyond"], float)
        v = d["fu"]["facilitatory/stored"]["per_neuron"]
        paper.append(np.array(v["paper"]["beyond"], float))
        sib.append(np.array(v["sibling"]["beyond"], float))
        per_scan[s] = float(np.median(sib[-1][:, int(np.argmin(abs(rb - 1)))]))
        for k, n in (d.get("null") or {}).items():
            t = np.array(n["per_neuron"]["truth"]["beyond"], float)
            null_truth[{"gauss/facilitatory": "A", "gauss_norm/facilitatory": "B"}[k]] = t[:, int(np.argmin(abs(rb - 1)))]
    paper, sib, close = np.vstack(paper), np.vstack(sib), np.array(close)

    sp = json.loads(inputs("mouse", "distance_profile_null_all_sib.json").read_text())
    tp = json.loads(inputs("mouse", "distance_profile_top75_slope_26865-5-17.json").read_text())
    rs = np.asarray(sp["r_beyond"], float)
    null_sib = {}
    for fam, m in (("gauss", "A"), ("gauss_norm", "B")):
        a, b = sp["null"][f"{fam}/facilitatory"], tp["null"][f"{fam}/facilitatory"]
        assert a["neurons"] == b["neurons"]
        field, base = np.asarray(b["srf_low"], float), np.asarray(a["srf_low"], float)  # slope field; profile's own unit
        x = np.array([np.interp(q, rs, p) for q, p in zip(field / base, np.asarray(a["per_neuron"]["sibling"]["beyond"], float))])
        null_sib[m] = dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)), field_median=float(np.median(field)))

    k1 = int(np.argmin(abs(rb - 1)))
    out = dict(stem=args.stem, n=len(sib), per_scan_sibling_median=per_scan, null_sibling=null_sib,
               close_centre=dict(n=int(close.sum()), sibling_median=float(np.median(sib[close, k1])),
                                 share_kept=float(np.median(sib[close, k1]) / np.median(sib[close, 0])),
                                 above_null_sibling_p95_B=float(100 * np.mean(sib[close, k1] > null_sib["B"]["p95"]))),
               null_truth={m: dict(median=float(np.median(x)), p95=float(np.percentile(x, 95))) for m, x in null_truth.items()},
               fu={})
    for r in RS:
        i = int(np.argmin(abs(rb - r)))
        x = sib[:, i]
        out["fu"][str(r)] = dict(paper_median=float(np.median(paper[:, i])), sibling_median=float(np.median(x)),
                                 sibling_iqr=[float(q) for q in np.percentile(x, [25, 75])],
                                 above_null_sibling_p95={m: float(100 * np.mean(x > null_sib[m]["p95"])) for m in null_sib})
    name = "null_vs_fu_slope" + ("" if args.stem.endswith("seedsib") else "_cfgsib")
    results("mouse", f"{name}.json").write_text(json.dumps(out, indent=1))

    print(f"n = {out['n']} neurons, nine scans; beyond the slope field (R = 1) unless stated")
    for m in ("A", "B"):
        print(f"Model {m}: truth {out['null_truth'][m]['median']:+.2f} (p95 {out['null_truth'][m]['p95']:+.2f}); "
              f"sibling {null_sib[m]['median']:+.2f} (p95 {null_sib[m]['p95']:+.2f})")
    for r, f in out["fu"].items():
        print(f"R = {r}: Fu paper {f['paper_median']:+.2f}, sibling {f['sibling_median']:+.2f} "
              f"[{f['sibling_iqr'][0]:+.2f}, {f['sibling_iqr'][1]:+.2f}], above null-sibling p95 "
              + ", ".join(f"{m} {p:.0f}%" for m, p in f["above_null_sibling_p95"].items()))
    print("per scan (sibling, R = 1):", {k: round(v, 1) for k, v in per_scan.items()})
    print("close centres:", {k: round(v, 2) for k, v in out["close_centre"].items()}, "| stem", args.stem)


if __name__ == "__main__":
    main()
