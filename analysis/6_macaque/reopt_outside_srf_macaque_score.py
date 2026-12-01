"""Macaque: score the stored surrounds re-optimised outside sRF_low (reopt_outside_srf_macaque.py) on another model,
by default the seed sibling (the sibling column for the re-optimisation, by SI group).

    python analysis/6_macaque/reopt_outside_srf_macaque_score.py [--role seedsib] [--device cpu]

Reads results/macaque/reopt_outside_srf_macaque<tag>.{json,npz} (images [centre, fac original, fac blanked, fac
re-optimised, sup original, sup blanked, sup re-optimised] per neuron) and the neuron indices of fu2026_v1_slope_mrf_gsf;
change = R / R_MEI - 1 (%), as the shipped scores. Check: the first --check neurons are also scored on the shipped twin
and compared with the stored values. Writes results/macaque/reopt_outside_srf_macaque<tag>_<role>.json.
"""
import argparse
import json
import os
import time

import numpy as np

from fu2026_letter_reply.common.records import Dataset
from fu2026_letter_reply.macaque.twin import MacaqueTwin
from fu2026_letter_reply.paths import inputs, results

FIELDS = ["fac_original", "fac_blanked", "fac_reopt", "sup_original", "sup_blanked", "sup_reopt"]


def score(twin, arrays, units, idx):
    out = {}
    for u in units:
        R = twin.respond(arrays[u], [idx[u]])[:, 0]
        out[u] = {f: float(p) for f, p in zip(FIELDS, 100 * (R[1:] / R[0] - 1))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="seedsib")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="")
    ap.add_argument("--check", type=int, default=5)
    args = ap.parse_args()
    t0 = time.time()
    args.tag = os.environ.get("MACAQUE_TAG", "") + args.tag  # before loading
    stored = json.loads(inputs("macaque", f"reopt_outside_srf_macaque{args.tag}.json").read_text())
    arrays = np.load(inputs("macaque", f"reopt_outside_srf_macaque{args.tag}.npz"))
    units = list(stored["neurons"])
    ds = Dataset("macaque", os.environ.get("MACAQUE_DS", "fu2026_v1_slope_mrf_gsf"))
    idx = {u: int(ds.load(u)[0]["index"]) for u in units}
    if args.check:
        chk = score(MacaqueTwin(device=args.device), arrays, units[:args.check], idx)
        dev = max(abs(chk[u][f] - stored["neurons"][u]["shipped"][f]) for u in chk for f in FIELDS)
        print(f"check on the shipped twin, {len(chk)} neurons: max deviation from the stored scores {dev:.3f} pts", flush=True)
    res = score(MacaqueTwin(device=args.device, role=args.role), arrays, units, idx)
    neurons = {u: dict(stored["neurons"][u], **{args.role: res[u]}) for u in units}
    p = results("macaque", f"reopt_outside_srf_macaque{args.tag}_{args.role}.json")
    p.write_text(json.dumps(dict(norm=stored["norm"], scale=stored["scale"], scored_on=args.role, neurons=neurons), indent=1))
    v = np.array([[res[u][f] for f in FIELDS] for u in units])
    print(f"{len(units)} neurons on {args.role} ({time.time() - t0:.0f} s): fac original {np.median(v[:, 0]):+.1f}%, "
          f"re-optimised {np.median(v[:, 2]):+.1f}%; sup {np.median(v[:, 3]):+.1f} / {np.median(v[:, 5]):+.1f}% -> {p}", flush=True)


if __name__ == "__main__":
    main()
