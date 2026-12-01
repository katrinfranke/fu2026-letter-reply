"""Merge the phase-scrambled naturals and the gratings of the peak group (SI >= 0.05) into one file
per scan and set, so the figure scripts load a single file.

    python analysis/4_surround_controls/merge_peak_outpaint.py

Per scan and set (nat_top20_pscr, gratings): outpaint_rsa_<d>_<set>_kte_reopt_outside_own (SI >= 0.1) +
outpaint_rsa_<d>_<set>_si050_kte_reopt_outside_own (0.05 <= SI < 0.1) ->
outpaint_rsa_<d>_<set>_peak_kte_reopt_outside_own{.json,_images.npz} in the same _seedsib folder. Same format as the
inputs (json "neurons" = union; npz neuron_ids / screen concatenated, per-neuron "<u>__..." keys copied, shared keys
from the SI >= 0.1 file, checked equal; "images_file" holds the absolute output path). The inputs are not changed; an
existing output stops the script. CPU only.
"""
import argparse
import json
import sys

import numpy as np

from fu2026_letter_reply.config import FU_SCANS as SCANS
from fu2026_letter_reply.paths import inputs, results

STEM = "kte_reopt_outside_own"


def merge(d, st):
    base = results("mouse", f"{d}_seedsib")  # output folder; the inputs are read with the overlay (paths.inputs)
    a, b, o = (base / f"outpaint_rsa_{d}_{st}{x}_{STEM}" for x in ("", "_si050", "_peak"))
    for p in (o.with_suffix(".json"), base / f"{o.name}_images.npz"):
        if p.exists():
            sys.exit(f"{p} exists; not overwriting")
    src = lambda name: inputs("mouse", f"{d}_seedsib", name)  # noqa: E731
    ja, jb = json.loads(src(f"{a.name}.json").read_text()), json.loads(src(f"{b.name}.json").read_text())
    za, zb = np.load(src(f"{a.name}_images.npz")), np.load(src(f"{b.name}_images.npz"))
    ida, idb = [str(x) for x in za["neuron_ids"]], [str(x) for x in zb["neuron_ids"]]
    assert not set(ida) & set(idb), d
    assert not set(ja["neurons"]) & set(jb["neurons"]), d
    J = {k: v for k, v in ja.items() if k not in ("neurons", "images_file")}
    J.update(images_file=str(base / f"{o.name}_images.npz"), merged_from=[a.name, b.name],
             note="peak group SI >= 0.05: SI >= 0.1 (23 Nov) + 0.05 <= SI < 0.1 (25 Nov), merge_peak_outpaint.py",
             neurons={**ja["neurons"], **jb["neurons"]})
    Z = {}
    for k in za.files:
        if "__" in k:
            Z[k] = za[k]
        elif k in ("neuron_ids", "screen"):
            Z[k] = np.concatenate([za[k], zb[k]])
        else:
            assert k in zb.files and za[k].shape == zb[k].shape and np.array_equal(za[k], zb[k]), (d, k)
            Z[k] = za[k]
    for k in zb.files:
        if "__" in k:
            assert k not in Z, (d, k)
            Z[k] = zb[k]
    o.with_suffix(".json").write_text(json.dumps(J, indent=1))
    np.savez_compressed(base / f"{o.name}_images.npz", **Z)
    return len(ida), len(idb)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    tot = {}
    for s in SCANS:
        d = f"{s}_fu_top75_n150_slope_mrf_gsf"
        for st in ("nat_top20_pscr", "gratings"):
            na, nb = merge(d, st)
            tot[st] = [x + y for x, y in zip(tot.get(st, [0, 0]), (na, nb))]
            print(f"{s} {st}: {na} + {nb} = {na + nb}", flush=True)
    print({k: f"{a} + {b} = {a + b}" for k, (a, b) in tot.items()})


if __name__ == "__main__":
    main()
