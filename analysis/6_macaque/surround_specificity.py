"""Is the facilitation outside the summation field specific to the optimised pattern? Contrast-matched content
in its place.

    python analysis/6_macaque/surround_specificity.py --species macaque --dataset fu2026_v1_mrf_gsf

Every neuron in size_comparison.json. Region: outside the MEI mask and outside a disk of the fitted-peak GSF at the
MEI contrast (the Letter's SF) on the size-tuning centre (``--rule fit95`` uses the 95% point, ``--rule hybrid`` the
main-text rule: the peak where SI(100%) >= 0.2, else the 95% point). Content placed
there, each scaled to the RMS (weighted by 1 - mask) that the facilitatory surround has there, clipped to the
pixel range:
  facilitatory   the neuron's own facilitatory surround (the reference)
  suppressive    its own suppressive surround
  scrambled      the facilitatory surround's region part, phase-scrambled (same amplitude spectrum), 10 draws
  other          facilitatory surrounds of 10 other neurons
  noise          1/f noise, 10 draws
  grating_iso / grating_orth   the preferred SF at the preferred orientation or orthogonal to it, 4 phases
Two contexts: "mei" (the masked MEI alone) and "inner" (the MEI plus the facilitatory surround inside the disk,
i.e. only the outer part replaced). Modulation = (response - context response) / context response.
Writes surround_specificity_<rule>.json.
"""
import numpy as np

from fu2026_letter_reply.common import cli, stimuli
from fu2026_letter_reply.common.hybrid import dataset_rule

N_DRAWS = 10
PHASES = np.linspace(0, 2 * np.pi, 5)[:-1]

ap = cli.parser(__doc__)
ap.add_argument("--rule", choices=("fitpeak", "fit95", "hybrid", "slope"), default="fitpeak",
                help="hybrid: the fitted peak where SI(100%%) >= 0.2, else the 95%% point (common.hybrid)")
ap.add_argument("--limit", type=int, default=None, help="first N neurons only (a test)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
ds, twin = cli.dataset(args), cli.twin(args)
g, u = twin.geometry, twin.units
comp = ds.read_json("size_comparison.json")["neurons"]
rules = dataset_rule(ds, g) if args.rule in ("hybrid", "slope") else None  # slope: main-text rule
ids = list(comp)[: args.limit]
loaded = {i: ds.load(i) for i in ids}
fy, fx = np.meshgrid(np.fft.fftfreq(g.height), np.fft.fftfreq(g.width), indexing="ij")
freq = np.hypot(fx, fy)


def weighted_sd(x, w):
    m = (x * w).sum() / w.sum()
    return float(np.sqrt((((x - m) ** 2) * w).sum() / w.sum()))


def matched(x, region, target):
    """x confined to the region and scaled to the target weighted SD there."""
    x = x * region
    sd = weighted_sd(x, region)
    return x * (target / sd) if sd > 0 else x


out = {}
for n, nid in enumerate(ids):
    r, a = loaded[nid]
    rng = np.random.default_rng(args.seed + r["index"])
    mask, centre = a["mask"], a["mei"] * a["mask"]
    x0, y0 = g.px_to_deg(r["rf"]["x"], r["rf"]["y"], px_origin=twin.px_origin)
    diam = rules[nid][args.rule] if rules else comp[nid]["mei"]["gsf"]["fitpeak" if args.rule == "fitpeak" else "fit95"]
    if not np.isfinite(diam):  # slope rule: the curve never rises, no field
        continue
    inside = stimuli.disk(g, x0, y0, diam / 2)
    region = (1 - mask) * (1 - inside)
    if region.sum() < 20:
        continue
    s_fac = a["facilitatory"] - centre  # already confined to 1 - mask
    outer = s_fac * (1 - inside)
    target = weighted_sd(outer, region)
    contents = {"facilitatory": [outer],
                "suppressive": [matched(a["suppressive"] - centre, region, target)]}
    spec = np.fft.fft2(outer)
    contents["scrambled"] = [matched(np.real(np.fft.ifft2(np.abs(spec) * np.exp(2j * np.pi * rng.random(spec.shape)))),
                                     region, target) for _ in range(N_DRAWS)]
    others = rng.choice([i for i in ids if i != nid], min(N_DRAWS, len(ids) - 1), replace=False)
    contents["other"] = [matched(loaded[o][1]["facilitatory"] - loaded[o][1]["mei"] * loaded[o][1]["mask"], region, target)
                         for o in others]
    amp = np.where(freq > 0, 1 / np.maximum(freq, 1e-9), 0)
    contents["noise"] = [matched(np.real(np.fft.ifft2(amp * np.fft.fft2(rng.standard_normal(mask.shape)))), region, target)
                         for _ in range(N_DRAWS)]
    st = r["size_tuning"]["mei"]
    ori, sf = (st["ori"], st["sf_cpd"]) if "ori" in st else (r["grating"]["ori"], r["grating"]["sf_cpd"])
    for name, o in (("grating_iso", ori), ("grating_orth", ori + np.pi / 2)):
        contents[name] = [matched(stimuli.grating(g, o, sf, p), region, target) for p in PHASES]
    contexts = {"mei": centre, "inner": centre + s_fac * inside}  # inner + outer = the full facilitatory surround
    images, labels = [], []
    for cname, ctx in contexts.items():
        images.append(ctx)
        labels.append((cname, None))
        for kind, xs in contents.items():
            for x in xs:
                images.append(np.clip(ctx + x, u.pixel_min, u.pixel_max))
                labels.append((cname, kind))
    R = twin.respond(np.stack(images), [r["index"]])[:, 0]
    res = dict(diameter=diam, region_px=float(region.sum()), target_rms=target)
    for cname in contexts:
        base = R[[i for i, (c, k) in enumerate(labels) if c == cname and k is None][0]]
        res[cname] = dict(response=float(base))
        for kind in contents:
            res[cname][kind] = [float(100 * (R[i] - base) / base) for i, (c, k) in enumerate(labels) if c == cname and k == kind]
    out[nid] = res
    if (n + 1) % 50 == 0:
        cli.log(f"{n + 1}/{len(ids)}")
ds.write_json(f"surround_specificity_{args.rule}{'' if args.limit is None else f'_test{args.limit}'}.json",
              dict(rule=args.rule, n_draws=N_DRAWS, neurons=out))
for cname in ("mei", "inner"):
    cli.log(f"{ds.name}, context {cname}: " + ", ".join(
        f"{k} {np.median([np.median(o[cname][k]) for o in out.values()]):+.1f}%" for k in next(iter(out.values()))[cname] if k != "response"))
