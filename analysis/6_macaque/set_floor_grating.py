"""Macaque set with the SF-floored preferred grating ("rerun this all for this new method").

    python analysis/6_macaque/set_floor_grating.py [--src fu2026_v1_slope_mrf_gsf] [--to fu2026_v1_floor_mrf_gsf]

Copies the records (and mei_contrast.json, energy_sizes.json) of --src to --to and sets each record's "grating" to the
best grating of its stored 100% screening landscape (36 ori x 21 SF x 36 phases, MEI-sized disk) with SF >= 1 cycle per
window (1 / the window's diameter = the MEI's 95%-energy equal-area diameter), as test_grating_screen_variants.py
"floor". The unconstrained grating is kept as "grating_unfloored". Then run size_tuning.py etc. on --to
(analysis/6_macaque/run.sh, stage P). Exclusions (excluded.json in --to): neurons whose floored grating drives them to less
than half of the unconstrained optimum (100% landscape; 5 of 233 incl. the one without a field,
which drops out by itself downstream).
"""
import argparse
import json
import shutil

import numpy as np

from fu2026_letter_reply.common.energy import energy_diameter
from fu2026_letter_reply.macaque import GEOMETRY as G
from fu2026_letter_reply.common.records import Dataset
from fu2026_letter_reply.paths import results

MIN_DRIVE = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="fu2026_v1_slope_mrf_gsf")
    ap.add_argument("--to", default="fu2026_v1_floor_mrf_gsf")
    args = ap.parse_args()
    src_ds, dst = Dataset("macaque", args.src), results("macaque", args.to)
    if (dst / "records").exists():  # results() creates the directory itself, so test its records
        raise SystemExit(f"{dst}/records exists; not overwriting")
    (dst / "records").mkdir(parents=True)
    for f in ("mei_contrast.json", "energy_sizes.json"):
        shutil.copy2(src_ds.input(f), dst / f)
    excluded, n_changed = {}, 0
    for nid in src_ds.ids():
        p = src_ds.input("records", f"{nid}.json")  # baseline overlay
        shutil.copy2(p, dst / "records" / p.name)
        shutil.copy2(p.with_suffix(".npz"), dst / "records" / p.with_suffix(".npz").name)
        r = json.loads(p.read_text())
        a = np.load(p.with_suffix(".npz"))
        if "grating_responses_100" not in a.files or "grating" not in r:
            continue
        L = a["grating_responses_100"].astype(float)
        oris, sfs, phs = a["grating_oris_100"], a["grating_sfs_cpd_100"], a["grating_phases_100"]
        diam = energy_diameter(a["mei"], G)
        ok = sfs >= 1 / diam - 1e-9
        i, j, k = np.unravel_index(np.argmax(np.where(ok[None, :, None], L, -np.inf)), L.shape)
        g = dict(r["grating"], ori=float(oris[i]), sf_cpd=float(sfs[j]), phase=float(phs[k]), response=float(L[i, j, k]),
                 sf_floor_cpd=float(1 / diam), drive_vs_unfloored=float(L[i, j, k] / L.max()))
        n_changed += int(abs(g["sf_cpd"] - r["grating"]["sf_cpd"]) > 1e-9 or abs(g["ori"] - r["grating"]["ori"]) > 1e-9)
        r["grating_unfloored"], r["grating"] = r["grating"], g
        (dst / "records" / p.name).write_text(json.dumps(r, indent=1))
        if g["drive_vs_unfloored"] < MIN_DRIVE:
            excluded[r["id"]] = dict(drive_vs_unfloored=g["drive_vs_unfloored"], sf_cpd=g["sf_cpd"])
    (dst / "excluded.json").write_text(json.dumps(dict(rule=f"floored grating drive < {MIN_DRIVE} of the unfloored optimum",
                                                       neurons=excluded), indent=1))
    (dst / "README.txt").write_text(f"Copy of {args.src} with the SF-floored preferred grating (set_floor_grating.py, "
                                    "24 Nov 2026); size tuning etc. rerun by analysis/6_macaque/run.sh (stage P).\n")
    print(f"{args.to}: gratings changed in {n_changed} records; excluded {sorted(excluded)}")


if __name__ == "__main__":
    main()
