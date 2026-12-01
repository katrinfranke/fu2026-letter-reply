"""Size-tuning curves of every neuron at each contrast, with Luca's raw read-outs, into its record.

    python analysis/2_field_sizes/size_tuning.py --species macaque [--contrasts 11 28 56 100]
    python analysis/2_field_sizes/size_tuning.py --species mouse --dataset 28447-2-12_fu_top75_n150_slope_mrf_gsf --radius-max R

The preferred grating (record "grating") inside disks centred on the RF, best of 36 phases; radii from 0 to
``radius-max`` deg in 41 steps (macaque default: Luca's grid, 0 to 2 code units = 2.27 deg). Read-outs:
gsf95_grid (diameter at the first grid radius above 95% of the baseline-subtracted peak), gsf95 (the same,
interpolated), peak, monotonic, suppression index. Contrasts: 11 / 28 / 56 / 100 (% Michelson) and "mei", the
dataset's MEI contrast (mei_contrast.json from sizes.py). Contrasts already in a record are skipped.
``--grating own``: each contrast uses the grating preferred at that contrast (record gratings[<contrast>], from
preferred_grating.py --contrast <contrast>) instead of the record's "grating"; size_tuning[<contrast>] keeps
the orientation, SF and search contrast used. ``--phase fixed``: every size at the grating's own (screening) phase
instead of the best of 36 phases per size (main text; the per-phase array is kept either way).
``--good-mrf``: only neurons whose 100% sparse-noise fit is good.
Arrays: curve_<contrast> (best phase per radius), curve_phases_<contrast> (radius x phase, every response),
radii_deg, size_tuning_phases.
"""
import numpy as np

from fu2026_letter_reply.common import cli
from fu2026_letter_reply.common.size_tuning import MICHELSON, PHASES_36, r95_interp, read_out, size_tuning_curves

ap = cli.parser(__doc__)
ap.add_argument("--contrasts", nargs="+", default=list(MICHELSON), choices=list(MICHELSON) + ["mei"])
ap.add_argument("--radius-max", type=float, default=None, help="deg; macaque default 2 * 2.67/2.35")
ap.add_argument("--n-radii", type=int, default=41)
ap.add_argument("--redo", action="store_true")
ap.add_argument("--grating", choices=("record", "own"), default="record",
                help="record: the record's grating at every contrast; own: the grating searched at each contrast")
ap.add_argument("--phase", choices=("best", "fixed"), default="best",
                help="best: best of 36 phases per size (Luca); fixed: the screening phase at every size")
cli.add_good_mrf(ap)
args = ap.parse_args()
ds, twin = cli.dataset(args), cli.twin(args)
if args.radius_max is None:
    if args.species != "macaque":
        raise SystemExit("--radius-max is required for the mouse")
    from fu2026_letter_reply.macaque import RADII_DEG as radii
else:
    radii = np.linspace(0, args.radius_max, args.n_radii)
mei_amp = (ds.read_json("mei_contrast.json") or {}).get("amplitude")
if "mei" in args.contrasts and mei_amp is None:
    raise SystemExit("run sizes.py first (mei_contrast.json)")
amps = {c: (mei_amp if c == "mei" else twin.units.amplitude(MICHELSON[c])) for c in args.contrasts}
ids = cli.ids(ds, args)
cli.log(f"{ds.name}: {len(ids)} neurons, contrasts {args.contrasts}, radii 0-{radii[-1]:.2f} deg")
for k, nid in enumerate(ids, 1):
    r = ds.load(nid, arrays=False)
    st, arrays = dict(r.get("size_tuning", {})), {}
    for c in args.contrasts:
        if c in st and not args.redo:
            continue
        amp = amps[c]
        g = r["gratings"][c] if args.grating == "own" else r["grating"]
        per_phase = size_tuning_curves(twin, r["index"], r["rf"]["x"], r["rf"]["y"], g["ori"], g["sf_cpd"], amp, radii,
                                       PHASES_36)
        if args.phase == "fixed":  # the phase of the 36 nearest to the screening phase
            ip = int(np.argmin(np.abs(((PHASES_36 - g["phase"] + np.pi) % (2 * np.pi)) - np.pi)))
            curve = per_phase[:, ip]
        else:
            curve = per_phase.max(axis=1)
        mono, r95, rpk, si = read_out(radii, curve)
        st[c] = dict(amplitude=amp, michelson=twin.units.michelson(amp), gsf95_grid=2 * r95, gsf95=2 * r95_interp(radii, curve),
                     peak=2 * rpk, monotonic=mono, suppression_index=si, ori=g["ori"], sf_cpd=g["sf_cpd"],
                     grating_contrast=g.get("contrast"), phase_rule=args.phase,
                     phase=float(g["phase"]) if args.phase == "fixed" else None)
        arrays[f"curve_{c}"] = curve
        arrays[f"curve_phases_{c}"] = per_phase.astype(np.float32)
    if arrays:
        ds.update(nid, dict(size_tuning=st), dict(radii_deg=np.asarray(radii), size_tuning_phases=PHASES_36, **arrays))
    if k % 25 == 0 or k == len(ids):
        cli.log(f"{k}/{len(ids)}")
