"""Prediction performance of the models for the 1,330 analysed mouse neurons (reply rework: new section
on in vivo vs in silico, model neuron and evaluator).

    python pipeline/shared/model_performance.py

Per neuron (records' model.corr_to_average, computed in si_criterion_sample.py): Fu et al.'s paper model (4-seed
ensemble, our stateless setting: eye at the training mean, modulator off), Pearson r between the prediction and the
average over repeats of the 100 test images; reliability = Fu's leave-one-out measure on the test repeats.
Neurons: those of the nine main sets with both slope fields (summation_rule.json "slope", "slope100") that the
evaluator scored (surround_outside_gsf.json of the _seedsib set); the original took this list from
final_summary.load_mouse, which applies the same filter. Groups: peak = SI >= 0.05, no peak = SI < 0.05.
Per scan (the seed sibling's validation.json, mouse.fu_twin.seedsib_validation; all recorded neurons, mean over
neurons per network): validation single-trial correlation and test correlation to the average (trial state) of Fu's
four seeds and of the evaluator's four seeds; ensemble agreement evaluator vs paper model over the test images (median
over the analysed neurons).
Reference (si_criterion_sample_<scan>.json): median test correlation of every recorded neuron and of the top-75% pool.
Writes results/mouse/model_performance.json and .md (the original wrote the .md to docs/).
"""
import argparse
import json

import numpy as np

from fu2026_letter_reply.config import FU_SCANS, PEAK_SI, eval_set, main_set
from fu2026_letter_reply.mouse.fu_twin import seedsib_validation
from fu2026_letter_reply.paths import inputs, results

# the "definition" field of the output, verbatim from the original docstring (so the json stays identical)
DEFINITION = (
    "Per neuron (records' model.corr_to_average, computed in si_criterion_sample.py): Fu et al.'s paper model (4-seed\n"
    "ensemble, our stateless setting: eye at the training mean, modulator off), Pearson r between the prediction and the\n"
    "average over repeats of the 100 test images; reliability = Fu's leave-one-out measure on the test repeats.\n"
    "Groups: peak = SI >= 0.05, no peak = SI < 0.05 (as final_summary.py).\n"
    "Per scan (models/fu_seedsib/<scan>/validation.json, all recorded neurons, mean over neurons per network): validation\n"
    "single-trial correlation and test correlation to the average (trial state) of Fu's four seeds and of the evaluator's\n"
    "four seeds; ensemble agreement evaluator vs paper model over the test images (median over the analysed neurons).\n"
    "Reference (si_criterion_sample_<scan>.json): median test correlation of every recorded neuron and of the top-75% pool.\n"
    "Writes results/mouse/model_performance.json and docs/model_performance.md.")


def rj(*p):
    f = inputs(*p)
    return json.loads(f.read_text()) if f.exists() else None


def analysed_neurons():
    """[(scan, unit, SI at 100%)] of the analysed neurons, as final_summary.load_mouse."""
    rows = []
    for s in FU_SCANS:
        rule = (rj("mouse", main_set(s), "summation_rule.json") or {}).get("neurons", {})
        og = (rj("mouse", eval_set(s), "surround_outside_gsf.json") or {}).get("neurons", {})
        if not (rule and og):
            continue
        for u, ru in rule.items():
            if not (np.isfinite(ru.get("slope", np.nan)) and np.isfinite(ru.get("slope100", np.nan))) or u not in og:
                continue
            rows.append(dict(scan=s, u=u, si=ru["si100"]))
    return rows


def q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return dict(n=int(v.size), median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)),
                mean=float(v.mean()))


def f(d, dec=2):
    return f"{d['median']:.{dec}f} [{d['q25']:.{dec}f}, {d['q75']:.{dec}f}]"


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rows = analysed_neurons()
    tc, rel, si, scan = [], [], [], []
    for r in rows:
        rec = json.loads(inputs("mouse", main_set(r["scan"]), "records", f"{r['u']}.json").read_text())
        tc.append(rec["model"]["corr_to_average"]), rel.append(rec["model"]["reliability"])
        si.append(r["si"]), scan.append(r["scan"])
    tc, rel, si, scan = map(np.array, (tc, rel, si, scan))
    peak, nopeak = si >= PEAK_SI, si < PEAK_SI
    out = dict(n=len(rows), definition=DEFINITION,
               test_corr=dict(all=q(tc), peak=q(tc[peak]), no_peak=q(tc[nopeak])),
               reliability=dict(all=q(rel), peak=q(rel[peak]), no_peak=q(rel[nopeak])),
               corr_tc_si=float(np.corrcoef(tc[np.isfinite(si)], si[np.isfinite(si)])[0, 1]), scans={})
    for s in FU_SCANS:
        v = json.loads(seedsib_validation(s).read_text())
        ref = rj("mouse", f"si_criterion_sample_{s}.json")
        pr = {k: dict(val=float(np.mean([p["val"] for p in v["prediction"][k]])),
                      test=float(np.mean([p["test_corr_to_average"] for p in v["prediction"][k]]))) for k in ("fu", "new")}
        out["scans"][s] = dict(n=int((scan == s).sum()), test_corr_median=float(np.median(tc[scan == s])),
                               all_recorded_median=ref["summary"]["all_test_corr_median"] if "summary" in ref else ref.get("all_test_corr_median"),
                               pool_median=ref["summary"]["pool_test_corr_median"] if "summary" in ref else ref.get("pool_test_corr_median"),
                               n_recorded=v["n_neurons"], paper_seeds=pr["fu"], evaluator_seeds=pr["new"],
                               ensemble_agreement=v["agreement"]["new_ensemble_vs_fu_ensemble"]["analysed"],
                               paper_seed_agreement=v["agreement"]["fu_vs_other_fu"]["analysed"])
    S = out["scans"]
    agg = lambda k: [S[s][k] for s in S]  # noqa: E731
    out["across_scans"] = dict(
        all_recorded_median=agg("all_recorded_median"), pool_median=agg("pool_median"),
        paper_val=[S[s]["paper_seeds"]["val"] for s in S], evaluator_val=[S[s]["evaluator_seeds"]["val"] for s in S],
        paper_test=[S[s]["paper_seeds"]["test"] for s in S], evaluator_test=[S[s]["evaluator_seeds"]["test"] for s in S],
        ensemble_agreement=agg("ensemble_agreement"))
    results("mouse", "model_performance.json").write_text(json.dumps(out, indent=1, default=float))

    T, R, A = out["test_corr"], out["reliability"], out["across_scans"]
    rng = lambda v, d=2: f"{min(v):.{d}f}–{max(v):.{d}f}"  # noqa: E731
    md = ["# Model performance, 1,330 analysed mouse neurons", "",
          "Generated by `pipeline/shared/model_performance.py` (25 Nov 2026) -> `results/mouse/model_performance.json`; do not "
          "edit by hand.", "", out["definition"], "",
          "| Neurons | n | Test correlation, paper model (median [IQR]) | Reliability |", "|---|---|---|---|",
          f"| all analysed | {T['all']['n']} | {f(T['all'])} | {f(R['all'])} |",
          f"| peak (SI ≥ {PEAK_SI:g}) | {T['peak']['n']} | {f(T['peak'])} | {f(R['peak'])} |",
          f"| no peak (SI < {PEAK_SI:g}) | {T['no_peak']['n']} | {f(T['no_peak'])} | {f(R['no_peak'])} |", "",
          f"Correlation of test correlation with SI across neurons: r = {out['corr_tc_si']:.2f}.", "",
          "| Scan | n | Test corr., analysed (median) | All recorded (median) | Top-75% pool (median) | Paper seeds val / test (mean) | Evaluator seeds val / test (mean) | Evaluator vs paper ensemble (analysed, median r) | Paper seed vs other three |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, v in S.items():
        md.append(f"| {s} | {v['n']} | {v['test_corr_median']:.2f} | {v['all_recorded_median']:.2f} | {v['pool_median']:.2f} | "
                  f"{v['paper_seeds']['val']:.3f} / {v['paper_seeds']['test']:.2f} | {v['evaluator_seeds']['val']:.3f} / "
                  f"{v['evaluator_seeds']['test']:.2f} | {v['ensemble_agreement']:.3f} | {v['paper_seed_agreement']:.3f} |")
    md += ["", f"Summary for the letter: paper-model test correlation of the analysed neurons, median {T['all']['median']:.2f} "
               f"(IQR {T['all']['q25']:.2f}–{T['all']['q75']:.2f}; scan medians {rng([v['test_corr_median'] for v in S.values()])}); "
               f"single networks, mean over all recorded neurons: validation r {rng(A['paper_val'], 3)} (paper seeds) and "
               f"{rng(A['evaluator_val'], 3)} (evaluator seeds), test r {rng(A['paper_test'])} and {rng(A['evaluator_test'])}; "
               f"evaluator and paper ensembles agree at r = {rng(A['ensemble_agreement'], 3)} (median over analysed neurons "
               f"per scan).", ""]
    doc = results("mouse", "model_performance.md")
    doc.write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
