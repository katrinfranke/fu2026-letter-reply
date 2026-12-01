"""Grating surrounds around the MEI itself: the masked MEI as centre, an iso- or ortho-oriented grating filling
the facilitatory surround's footprint outside the MEI mask, at the facilitatory surround's RMS contrast there
("matched") or the MEI's ("mei"). Footprint (--region): "fu" (default) = Fu et al.'s stored
surround mask (z-score threshold, closing, largest object, convex hull, Gaussian sigma 1 px) x (1 - MEI mask): soft,
convex, no holes; "energy" = the surround's 95%-energy region (common.energy.energy_region), hard-edged and ragged,
sometimes with holes (the first runs; outputs kept as mei_grating_surrounds_energy95.json); "hull85" = the closed
energy hull of the MEI + facilitatory composite (common.energy.energy_hull, fraction 0.85) x (1 - MEI mask), the
macaque footprint (Fu's z-masks hold ~60% of the macaque surround energy; macaque records have no
separate surround mask) -> mei_grating_surrounds_hull85.json.

    python analysis/4_surround_controls/mei_grating_surrounds.py --species mouse --dataset 26865-5-17_fu_top75_n150_slope_mrf_gsf_seedsib

Companion to grating_surrounds.py (grating centre). Grating = the neuron's preferred grating at MEI contrast
(size_tuning["mei"]), 4 phases; the surround is scaled to the target RMS within the region (common.surround._matched),
images clipped to the pixel range. Per neuron: modulation (%) of the masked-MEI response for each condition and
phase, the surround alone as a share of the MEI's drive above grey, and the optimised surrounds' modulation.
Writes mei_grating_surrounds.json.
"""
import numpy as np

from fu2026_letter_reply.common import cli, stimuli
from fu2026_letter_reply.common.surround import _matched
from fu2026_letter_reply.common.units import mei_rms_contrast
from fu2026_letter_reply.common.energy import energy_hull, energy_region

PHASES = np.arange(4) * np.pi / 2

ap = cli.parser(__doc__)
ap.add_argument("--region", choices=("fu", "energy", "hull85"), default="fu")
args = ap.parse_args()
ds, twin = cli.dataset(args), cli.twin(args)
g, u = twin.geometry, twin.units
comp = ds.read_json("size_comparison.json")["neurons"]
out = {}
for n, nid in enumerate(comp):
    r, a = ds.load(nid)
    mei, mask = a["mei"], a["mask"]
    centre = mei * mask
    grey = np.full_like(centre, u.gray)
    x0, y0 = g.px_to_deg(r["rf"]["x"], r["rf"]["y"], px_origin=twin.px_origin)
    st = r["size_tuning"]["mei"]
    sur = a["facilitatory"] - centre
    if args.region == "fu":
        region = a["facilitatory_mask"].astype(float) * (1 - mask)
    elif args.region == "hull85":
        region = energy_hull(a["facilitatory"], mask).astype(float) * (1 - mask)
    else:
        region = energy_region(sur, gray=0.0).astype(float) * (1 - mask)
    targets = dict(matched=mei_rms_contrast(sur, region), mei=mei_rms_contrast(mei, mask))
    images, keys = [grey, centre], []
    for amp_name, target in targets.items():
        for o_name, o in (("iso", st["ori"]), ("ortho", st["ori"] + np.pi / 2)):
            for ph in PHASES:
                s = _matched(stimuli.grating(g, o, st["sf_cpd"], ph), region, target)
                images += [centre + s, grey + s]
                keys.append((amp_name, o_name))
    R = twin.respond(np.clip(np.stack(images), u.pixel_min, u.pixel_max), [r["index"]])[:, 0]
    gr, base = float(R[0]), float(R[1])
    res = dict(grey=gr, centre=base, region=args.region, region_px=float(region.sum()), targets=targets,
               d_mei=r["sizes"]["mei"], d_surround=r["sizes"]["facilitatory"],
               optimised={k: r["surrounds"][k]["modulation_pct"] for k in ("facilitatory", "suppressive")})
    for i, (amp_name, o_name) in enumerate(keys):
        e = res.setdefault(amp_name, {})
        e.setdefault(o_name, []).append(100 * (float(R[2 + 2 * i]) - base) / base if base else float("nan"))
        e.setdefault(f"{o_name}_alone", []).append(float((R[3 + 2 * i] - gr) / (base - gr)) if base != gr else float("nan"))
    out[nid] = res
    if (n + 1) % 50 == 0:
        cli.log(f"{n + 1}/{len(comp)}")
ds.write_json({"fu": "mei_grating_surrounds.json", "energy": "mei_grating_surrounds_energy95.json",
               "hull85": "mei_grating_surrounds_hull85.json"}[args.region],
              dict(region=args.region, neurons=out))
for amp in targets:
    iso = np.array([np.mean(o[amp]["iso"]) for o in out.values()])
    iso_best = np.array([np.max(o[amp]["iso"]) for o in out.values()])
    ortho = np.array([np.mean(o[amp]["ortho"]) for o in out.values()])
    alone = np.array([np.mean(o[amp]["iso_alone"]) for o in out.values()])
    cli.log(f"{ds.name} {amp}: iso {np.median(iso):+.1f}% (>0 in {100 * np.mean(iso > 0):.0f}%; best phase {np.median(iso_best):+.1f}%), "
            f"ortho {np.median(ortho):+.1f}% ({100 * np.mean(ortho > 0):.0f}%), iso alone {np.median(alone):.3f}")
cli.log(f"{ds.name} optimised facilitatory {np.median([o['optimised']['facilitatory'] for o in out.values()]):+.1f}%")
