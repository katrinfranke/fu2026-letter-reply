"""Target neurons of the natural-surround closed-loop experiments (loops 30-32), for their model records (stage N).

    python analysis/3_in_vivo/closed_loop_targets.py [--loop-groups 30 31 32]

Fu et al.'s stored records (<scan>_fu, make_fu_records.py) hold the 100-200 best neurons per scan, which miss most
targets of loops 30-32 (day-1 scans 28447-2-12, 28543-3-18, 28340-2-18). Their model records are made from a list of
the targets instead (make_fu_records.py --units <list> --suffix _cl, then tier 1 as <day1>_fu_cl_n500_s5_mrf_gsf;
analysis/3_in_vivo/run.sh). The list = every day-1 unit matched in the extracted response scans of these loops
(s5_invivo_extract.py --out-dir s5_invivo_whole), sorted, one per line.

The original lists (results/mouse/s5_invivo_whole/targets_<day1>.txt) were written by hand from the same
extracts; this script reproduces them exactly (32 / 115 / 69 units).
Writes results/mouse/s5_invivo_whole/targets_<day1>.txt.
"""
import argparse
import json

from fu2026_letter_reply.paths import inputs_glob, results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loop-groups", type=int, nargs="+", default=[30, 31, 32])
    ap.add_argument("--dir", default="s5_invivo_whole", help="extract directory under results/mouse")
    args = ap.parse_args()
    targets = {}
    for js in inputs_glob("*.json", "mouse", args.dir):
        d = json.loads(js.read_text())
        if d["loop_group"] in args.loop_groups:
            targets.setdefault(d["day1"], set()).update(int(n["day1_unit"]) for n in d["neurons"].values())
    for day1, units in sorted(targets.items()):
        p = results("mouse", args.dir, f"targets_{day1}.txt")
        p.write_text("\n".join(str(u) for u in sorted(units)))  # no final newline, as the original lists
        print(f"{day1}: {len(units)} target units -> {p}")


if __name__ == "__main__":
    main()
