"""Macaque: surrounds re-optimised outside the low-contrast summation field with Fu et al.'s full-field norm
(the macaque counterpart of analysis/4_surround_controls/reopt_outside_srf.py, supporting evidence; shipped model only).

    python analysis/6_macaque/reopt_outside_srf_macaque.py [--neurons n381 n434 ...] [--tag _test]

Neurons: the 233 of Figure 4 (distance_profile_macaque_slope.json; good sparse-noise RF, slope field), or --neurons.
Dataset fu2026_v1_slope_mrf_gsf: Fu et al.'s macaque MEIs, masks and surrounds (shipped twin), sRF_low = slope rule at
5%/deg (summation_rule.json "slope"), centred on the 100% sparse-noise RF (px_to_deg with the twin's pixel origin, as
distance_profile_macaque.py). Facilitatory ("max") and suppressive ("min") surround optimised again on the shipped twin
(fu2026_letter_reply.macaque.surround_opt, Luca's create_surround settings), the MEI fixed, contrast only outside the MEI mask
and outside the sRF_low disk (stimuli.disk, hard, as the blanking in Figure 4c), norm="full": surround SD 0.1 measured with
weights 1 - mask over the whole surround area. Scored on the shipped twin: MEI (masked), original surround, original
blanked inside sRF_low, re-optimised; change = R / R_MEI - 1 (%).
Writes results/macaque/reopt_outside_srf_macaque<tag>.{json,npz} (npz keys <id> = images [centre, fac original, fac
blanked, fac re-optimised, sup original, sup blanked, sup re-optimised], <id>_disk). (The original's preview sheet for <= 12 neurons is cut.)
"""
import argparse
import json
import time

import numpy as np  # noqa: E402

from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.records import Dataset  # noqa: E402
from fu2026_letter_reply.macaque import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.macaque.twin import MacaqueTwin  # noqa: E402
from fu2026_letter_reply.macaque.sets import DS, TAG  # noqa: E402  (SF-floor rerun: MACAQUE_DS=fu2026_v1_floor_mrf_gsf MACAQUE_TAG=_floor)
from fu2026_letter_reply.paths import inputs, results  # noqa: E402

KINDS = {"facilitatory": "max", "suppressive": "min"}
FIELDS = ["fac_original", "fac_blanked", "fac_reopt", "sup_original", "sup_blanked", "sup_reopt"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neurons", nargs="+", default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--norm", choices=("full", "allowed"), default="full")
    ap.add_argument("--scale", type=float, default=1.0, help="grey disk = scale x sRF_low")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    args.tag = TAG + args.tag
    if args.scale != 1:
        args.tag += f"_x{args.scale:g}"
    t0 = time.time()
    ds = Dataset("macaque", DS)
    rule = ds.read_json("summation_rule.json")["neurons"]
    units = args.neurons or json.loads(inputs("macaque", f"distance_profile_macaque_slope{TAG}.json").read_text())["neurons"]
    ex = ds.read_json("excluded.json")  # SF-floor set: neurons the floored grating drives < 50% (set_floor_grating.py)
    if ex and not args.neurons:
        units = [u for u in units if u not in ex["neurons"]]
    twin = MacaqueTwin()
    recs = [ds.load(u) for u in units]
    idx = [int(r["index"]) for r, _ in recs]
    meis, masks = [a["mei"] for _, a in recs], [a["mask"] for _, a in recs]
    disks = []
    for (r, _), u in zip(recs, units):
        x0, y0 = G.px_to_deg(r["rf"]["x"], r["rf"]["y"], px_origin=twin.px_origin)
        disks.append(stimuli.disk(G, x0, y0, args.scale * rule[u]["slope"] / 2))
    allowed = [(1 - m) * (1 - d) for m, d in zip(masks, disks)]
    reopt = {k: [] for k in KINDS}
    for b in range(0, len(units), args.batch):
        sl = slice(b, b + args.batch)
        for kind, obj in KINDS.items():
            full, _ = twin.optimize_surrounds(idx[sl], meis[sl], masks[sl], allowed=allowed[sl], objective=obj, norm=args.norm)
            reopt[kind] += list(full)
        log(f"{min(b + args.batch, len(units))}/{len(units)} neurons re-optimised ({time.time() - t0:.0f} s)")
    out, arrays = {}, {}
    for j, ((r, a), u) in enumerate(zip(recs, units)):
        centre = a["mei"] * a["mask"]
        row = [centre]
        for k_, kind in enumerate(KINDS):
            orig = a[kind]
            row += [orig, centre + (orig - centre) * (1 - disks[j]), reopt[kind][j]]
        im = np.stack(row)
        R = twin.respond(im, [idx[j]])[:, 0]
        pct = 100 * (R[1:] / R[0] - 1)
        out[u] = dict(si=rule[u].get("si100"), srf_low=rule[u]["slope"], allowed_frac=float(allowed[j].sum() / (1 - masks[j]).sum()),
                      shipped={f: float(p) for f, p in zip(FIELDS, pct)})
        arrays[u], arrays[f"{u}_disk"] = im, disks[j]
    results("macaque", f"reopt_outside_srf_macaque{args.tag}.json").write_text(json.dumps(dict(norm=args.norm, scale=args.scale, neurons=out), indent=1))
    np.savez_compressed(results("macaque", f"reopt_outside_srf_macaque{args.tag}.npz"), **arrays)
    v = np.array([[e["shipped"][f] for f in FIELDS] for e in out.values()])
    log(f"{len(out)} neurons, medians (shipped twin): facilitatory original {np.median(v[:, 0]):+.1f}%, blanked {np.median(v[:, 1]):+.1f}%, "
        f"re-optimised {np.median(v[:, 2]):+.1f}% ({np.mean(v[:, 2] > 0) * 100:.0f}% > 0); suppressive {np.median(v[:, 3]):+.1f} / "
        f"{np.median(v[:, 4]):+.1f} / {np.median(v[:, 5]):+.1f}%")


if __name__ == "__main__":
    main()
