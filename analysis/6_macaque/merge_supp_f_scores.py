"""Merge the outpainting scores of the Fig. S1f candidates (n342 in place of n185).

    python analysis/6_macaque/merge_supp_f_scores.py [--out supp_f_candidates_merged_20261130]

Reads the scores written by supp_k_outpaint_scores.py for the four panel-k neurons (supp_k_outpaint_scores.json), the first 16
candidates (supp_f_candidate_scores.json) and the next 8 (supp_f_candidate_scores2.json), and merges them in that order (a later
file wins for a neuron in both: n122 / n089 are in the first two, n178 / n062 / n348 in the last two). Writes
results/macaque/<out>.json (units in order of first appearance; same layout as the inputs), which supp_figure_macaque.py reads.
The original run merged them in a one-off command; this reproduces its contents (value for value; the original file has no indentation).
"""
import argparse
import json

from fu2026_letter_reply.paths import inputs, results

PARTS = ("supp_k_outpaint_scores", "supp_f_candidate_scores", "supp_f_candidate_scores2")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="supp_f_candidates_merged_20261130")
    args = ap.parse_args()
    units, neurons, pres = [], {}, set()
    for name in PARTS:
        d = json.loads(inputs("macaque", f"{name}.json").read_text())
        pres.add(d["presentation"])
        units += [u for u in d["units"] if u not in units]
        neurons.update(d["neurons"])
    assert len(pres) == 1, pres
    results("macaque", f"{args.out}.json").write_text(json.dumps(dict(units=units, presentation=pres.pop(), neurons=neurons), indent=1))
    print(len(units), "neurons ->", results("macaque", f"{args.out}.json"))


if __name__ == "__main__":
    main()
