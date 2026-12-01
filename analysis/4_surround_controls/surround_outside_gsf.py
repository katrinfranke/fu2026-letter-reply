"""Surround modulation left when the optimised surround is blanked inside the summation field.

    python analysis/4_surround_controls/surround_outside_gsf.py --species macaque --dataset fu2026_v1_mrf_gsf
    python analysis/4_surround_controls/surround_outside_gsf.py --species mouse --dataset 26865-5-17_fu_top75_n150_slope_mrf_gsf_seedsib

Every neuron in size_comparison.json. The composites are mei * mask + surround (Fu et al.'s ChangeSurroundStd,
both species), so surround = composite - mei * mask. Each condition shows the masked MEI plus the surround set
to grey inside a hard disk on the size-tuning centre, of diameter ``k`` x the MEI-contrast GSF (95% of the
better fit; k = 0 is the full composite), or the 100% GSF, or the MEI-contrast GSF centred on the MEI mask's
centroid instead, or the fitted peak of each contrast's curve ("peak", "peak100"; the Letter's SF), or the slope-rule
field of the main text ("slope", "slope100"; common.size_tuning.slope_field, every neuron). "s5_near_only"
is the opposite manipulation, Fu et al.'s Suppl. Fig. S5: the surround kept only inside their extended mask
(common.masks.extended_mask), the MEI plus a thin ring, and blanked farther out; its equal-area diameter is stored. The surround is not re-optimised (restricted_surrounds.py re-optimises it). By default it is
not renormalised either, so blanking also lowers its contrast; ``--rescale`` scales what is left back to the
surround's original contrast (its SD weighted by 1 - mask, the quantity Fu et al. fix at 0.1), clipped to the
pixel range. Modulation = (response - masked-MEI response) / masked-MEI response. Writes
surround_outside_gsf.json (or surround_outside_gsf_rescaled.json).
"""
import numpy as np

from fu2026_letter_reply.common import cli, stimuli
from fu2026_letter_reply.common.masks import extended_mask
from fu2026_letter_reply.common.hybrid import dataset_rule
from fu2026_letter_reply.common.size_tuning import hybrid_rule

KS = (0, 0.5, 0.75, 1, 1.25, 1.5, 2)
KINDS = ("facilitatory", "suppressive")

ap = cli.parser(__doc__)
ap.add_argument("--rescale", action="store_true", help="restore the blanked surround's contrast")
args = ap.parse_args()
ds, twin = cli.dataset(args), cli.twin(args)
g, u = twin.geometry, twin.units
comp = ds.read_json("size_comparison.json")["neurons"]
xs, ys = g.pixel_centres_deg
out = {}


def weighted_sd(x, w):
    m = (x * w).sum() / w.sum()
    return float(np.sqrt((((x - m) ** 2) * w).sum() / w.sum()))


def blanked(center, s, d, sur_w):
    """MEI + surround set to grey inside disk ``d``; with --rescale, the rest scaled back to the surround's
    original contrast. Returns the image, the gain and the share of pixels clipped to the pixel range."""
    b = s * (1 - d)
    gain = weighted_sd(s, sur_w) / max(weighted_sd(b, sur_w), 1e-12) if args.rescale else 1.0
    img = center + gain * b
    clipped = float(((img < u.pixel_min) | (img > u.pixel_max)).mean())
    return np.clip(img, u.pixel_min, u.pixel_max), gain, clipped

RULE = dataset_rule(ds, g)  # SI at 100% per neuron (common.hybrid)
for n, nid in enumerate(comp):
    r, a = ds.load(nid)
    center = a["mei"] * a["mask"]
    gsf = {c: comp[nid][c]["gsf"]["fit95"] for c in ("mei", "100")}
    peak = {c: comp[nid][c]["gsf"]["fitpeak"] for c in ("mei", "100")}
    x0, y0 = g.px_to_deg(r["rf"]["x"], r["rf"]["y"], px_origin=twin.px_origin)
    w = a["mask"] / a["mask"].sum()
    mx, my = float((xs * w).sum()), float((ys * w).sum())  # MEI mask centroid (deg)
    disks = {f"x{k:g}": stimuli.disk(g, x0, y0, k * gsf["mei"] / 2) for k in KS}
    disks["gsf100"] = stimuli.disk(g, x0, y0, gsf["100"] / 2)
    disks["x1_mei_centre"] = stimuli.disk(g, mx, my, gsf["mei"] / 2)
    disks["peak"] = stimuli.disk(g, x0, y0, peak["mei"] / 2)
    disks["peak100"] = stimuli.disk(g, x0, y0, peak["100"] / 2)
    # hybrid rule for both fields: the peak where the 100% curve is suppressed (SI >= HYBRID_SI), else the 95% point
    hyb = {c: hybrid_rule(RULE[nid]["si100"], gsf[c], peak[c])[0] for c in ("mei", "100")}
    disks["hybrid"] = stimuli.disk(g, x0, y0, hyb["mei"] / 2)
    disks["hybrid100"] = stimuli.disk(g, x0, y0, hyb["100"] / 2)
    # slope rule (main text), every neuron: sRF_low = MEI contrast, sRF_high = 100%
    slo = {"mei": RULE[nid]["slope"], "100": RULE[nid]["slope100"]}
    if np.isfinite(slo["mei"]):  # a curve that never rises has no field: no condition (summaries exclude it)
        disks["slope"] = stimuli.disk(g, x0, y0, slo["mei"] / 2)
    if np.isfinite(slo["100"]):
        disks["slope100"] = stimuli.disk(g, x0, y0, slo["100"] / 2)
    ext = extended_mask(a["mask"])
    disks["s5_near_only"] = 1 - ext  # blank where the extended mask is not: the surround is kept only inside it
    images, labels, extra = [center], [("base", None)], []
    for kind in KINDS:
        s = a[kind] - center
        for cond, d in disks.items():
            img, gain, clipped = blanked(center, s, d, 1 - a["mask"])
            images.append(img)
            labels.append((kind, cond))
            extra.append(dict(gain=gain, clipped=clipped))
    resp = twin.respond(np.stack(images), [r["index"]])[:, 0]
    base = float(resp[0])
    res = dict(base=base, stored_base=r["mei"]["masked_response"], gsf=gsf, peak=peak, hybrid=hyb, slope=slo,
               si100=RULE[nid]["si100"], s5_extended_diameter=g.equal_area_diameter(ext),
               rf_to_mei_centre_deg=float(np.hypot(mx - x0, my - y0)))
    for kind in KINDS:
        s = a[kind] - center
        e = float((s ** 2).sum())
        res[kind] = {cond: dict(modulation_pct=100 * (float(resp[i]) - base) / base,
                                removed_energy=float(((s * disks[cond]) ** 2).sum() / e), **extra[i - 1])
                     for i, (k, cond) in enumerate(labels) if k == kind}
        res[kind]["stored_modulation_pct"] = r["surrounds"][kind]["modulation_pct"]
    out[nid] = res
    if (n + 1) % 50 == 0:
        cli.log(f"{n + 1}/{len(comp)}")
ds.write_json("surround_outside_gsf_rescaled.json" if args.rescale else "surround_outside_gsf.json",
              dict(ks=KS, rescaled=args.rescale, neurons=out))
for kind in KINDS:
    full = np.array([o[kind]["x0"]["modulation_pct"] for o in out.values()])
    stored = np.array([o[kind]["stored_modulation_pct"] for o in out.values()])
    cli.log(f"{ds.name} {kind}: full composite {np.median(full):+.1f}% (stored {np.median(stored):+.1f}%); "
            + ", ".join(f"{c} {np.median([o[kind][c]['modulation_pct'] for o in out.values() if c in o[kind]]):+.1f}%"
                        for c in [f"x{k:g}" for k in KS[1:]] + ["gsf100", "x1_mei_centre", "peak", "peak100", "hybrid",
                                                                 "hybrid100", "slope", "slope100", "s5_near_only"]))
