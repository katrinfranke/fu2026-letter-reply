"""In vivo modulation by the whole surround in target neurons whose MEI is larger than sRF_low, over all of Fu et al.'s
closed-loop experiments with a model of the day-1 scan.

    python analysis/3_in_vivo/invivo_whole_mei_larger.py

Sources (s5_invivo_extract.py):
  results/mouse/s5_invivo        the cropped-surround experiments (Fu's Suppl. Fig. S5; loops 18-22), as in
                                 s5_invivo_mei_larger.py;
  results/mouse/s5_invivo_whole  whole-surround experiments without crops (loops 14 = 26426-11-19 "surround new",
                                 17 = 26614-4-11 "surround exc control", 40 = 30746-2-11 "diffusion surround[ noInh]",
                                 30-32 = 28447-2-12, 28543-3-18, 28340-2-18 "natural surround minmax": the surrounds
                                 are Fu's comparison copies compare_exc / compare_inh, r 0.8-0.98 with the stored
                                 facilitatory / suppressive surrounds of the same neuron).
Size tuning and geometry: <day1>_fu_n200_s5_mrf_gsf (run_fu_s5_slope.sh; s5_invivo_faronly.geometry), or for loops
30-32 <day1>_fu_cl_n500_s5_mrf_gsf (records of the targets only: make_fu_records.py --units ... --suffix _cl, target list
from closed_loop_targets.py; same protocol; analysis/3_in_vivo/run.sh). A neuron shown in several response scans of one loop (10 in loop 30) has its trials pooled (one entry).
Test: MEI vs MEI + whole surround (Fu's Fig. 2E comparison); modulation = 100 * (mean response / mean response to the
MEI - 1) per neuron x response scan; medians; one-sided Wilcoxon signed-rank on the mean responses. In loop 14 the
suppressive composite has its own matched MEI (mei_modified_inh: the same MEI, r = 0.998, mean and contrast adjusted);
it is the base there ("sup base = mei_modified" reported as a check).
Writes results/mouse/invivo_whole_mei_larger.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s5_invivo_faronly as F  # noqa: E402
from fu2026_letter_reply.paths import inputs_glob, results  # noqa: E402

DIRS = {"crop": "s5_invivo", "whole": "s5_invivo_whole"}


def load(sup_base="mei_modified_inh"):
    out = {}
    for src, d_ in DIRS.items():
        for js in inputs_glob("*.json", "mouse", d_):
            d = json.loads(js.read_text())
            z = np.load(js.with_suffix(".npz"))
            for key, n in d["neurons"].items():
                def r(cl):
                    k = f"{key}/{cl}/image"
                    return z[k] if k in z.files else None
                mei = r("mei_modified")
                mei_sup = r(sup_base) if r(sup_base) is not None else mei
                fac = r("exc_surround") if r("exc_surround") is not None else r("compare_exc")
                sup = r("inh_surround") if r("inh_surround") is not None else r("compare_inh")
                row = dict(src=src, loop=d["loop_group"], mouse=d["day1"], scan=d["scan"], unit=n["day1_unit"],
                           mei=mei, mei_sup=mei_sup, fac=fac, sup=sup)
                k = (d["loop_group"], d["day1"], n["day1_unit"])
                if k in out:  # the same neuron in another response scan of this loop: pool its trials
                    for c_ in ("mei", "mei_sup", "fac", "sup"):
                        a_, b_ = out[k][c_], row[c_]
                        out[k][c_] = a_ if b_ is None else b_ if a_ is None else np.concatenate([a_, b_])
                    out[k]["scan"] += "+" + d["scan"]
                else:
                    out[k] = row
    return list(out.values())


def geometry(day1, unit, cache={}):
    """s5_invivo_faronly.geometry on <day1>_fu_n200_s5_mrf_gsf, else on the targets-only <day1>_fu_cl_n500_s5_mrf_gsf."""
    if (day1, unit) not in cache:
        g = F.geometry(day1, unit)
        if g is None:
            F.SOURCES["cl"], F.SOURCE = "{day1}_fu_cl_n500_s5_mrf_gsf", "cl"
            try:
                g = F.geometry(day1, unit, {})  # own cache: F.geometry has cached None for the s5 source
            finally:
                F.SOURCE = "s5"
        cache[(day1, unit)] = g
    return cache[(day1, unit)]


def summarise(rows, kind):
    base = "mei" if kind == "fac" else "mei_sup"
    v = [r for r in rows if r[base] is not None and r[kind] is not None and r[base].mean() > 0]
    if len(v) < 5:
        return dict(n=len(v))
    m = np.array([r[base].mean() for r in v])
    f = np.array([r[kind].mean() for r in v])
    mf = 100 * (f / m - 1)
    alt = "greater" if kind == "fac" else "less"
    return dict(n=len(v), n_neurons=len({(r["mouse"], r["unit"]) for r in v}),
                mice=sorted({r["mouse"].split("-")[0] for r in v}),
                per_day1={s: int(sum(r["mouse"] == s for r in v)) for s in sorted({r["mouse"] for r in v})},
                whole_pct=float(np.median(mf)), iqr=[float(np.percentile(mf, 25)), float(np.percentile(mf, 75))],
                right_sign_pct=float(np.mean(mf > 0 if kind == "fac" else mf < 0) * 100),
                p=float(wilcoxon(f, m, alternative=alt).pvalue))


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    F.SOURCE = "s5"
    num = {}
    for label, sup_base in (("main", "mei_modified_inh"), ("sup base = mei_modified", "mei_modified")):
        rows = load(sup_base)
        for r in rows:
            r["geo"] = geometry(r["mouse"], r["unit"])
        have = [r for r in rows if r["geo"] is not None and np.isfinite(r["geo"]["lo"])]
        big = [r for r in have if r["geo"]["mei_d"] > r["geo"]["lo"]]
        res = dict(n_target_pairs=len(rows), n_with_srf_low=len(have), n_mei_larger=len(big),
                   no_size_tuning=sorted({r["mouse"] for r in rows if r["geo"] is None}),
                   mei_deg=float(np.median([r["geo"]["mei_d"] for r in big])),
                   srf_low_deg=float(np.median([r["geo"]["lo"] for r in big])),
                   si_ge_0p1_pct=float(np.mean([r["geo"]["si"] >= 0.1 for r in big]) * 100))
        for kind in ("fac", "sup"):
            res[kind] = {
                "crop experiments, MEI > sRF_low": summarise([r for r in big if r["src"] == "crop"], kind),
                "all experiments, MEI > sRF_low": summarise(big, kind),
                "all experiments, MEI > sRF_low, SI >= 0.1": summarise([r for r in big if r["geo"]["si"] >= 0.1], kind),
                "all experiments, with sRF_low": summarise(have, kind),
                "new experiments only, MEI > sRF_low": summarise([r for r in big if r["src"] == "whole"], kind),
            }
            for lab, e in res[kind].items():
                if e["n"] >= 5:
                    print(f"[{label}] {kind} {lab:44s} n {e['n']:4d} ({e['n_neurons']} neurons, {len(e['mice'])} mice): "
                          f"{e['whole_pct']:+.1f}% (p {e['p']:.1e}; right sign {e['right_sign_pct']:.0f}%) {e['per_day1']}")
        num[label] = res
    out = results("mouse", "invivo_whole_mei_larger.json")
    out.write_text(json.dumps(num, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
