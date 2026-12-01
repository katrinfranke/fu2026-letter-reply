"""Preferred grating of every neuron (fu2026_letter_reply.common.size_tuning.preferred_grating), into its record.

    python analysis/2_field_sizes/preferred_grating.py --species macaque
    python analysis/2_field_sizes/preferred_grating.py --species mouse --dataset 28447-2-12_fu_top75_n150_slope_mrf_gsf --sf-min A --sf-max B [--window rf]

Luca's search: 36 orientations x the spatial-frequency grid x 36 phases at 11% Michelson, full field.
``--window rf``: each neuron sees its gratings only inside a disk of its RF diameter around its RF centre
(needs rf_mapping.py first). ``--window gsf``: inside a disk of its summation field (record
size_tuning[--window-contrast].gsf95, e.g. from a first, full-field pass) around its RF centre.
``--window mei``: inside a disk of the neuron's MEI size (equal-area diameter of the 95%-energy region,
common.energy) around its RF centre (the screening of the main text).
``--window fixed --window-deg D``: inside a disk of D deg around each RF centre, the same for every neuron
(as Coen-Cagli, Kohn & Schwartz 2015 and Nurminen et al. 2018, who used 1-deg gratings at 2-5 deg
eccentricity). ``--round-centre`` centres each window on the pixel nearest the RF centre, so neurons whose
centres round to the same pixel see the same stimuli and share one pass (macaque: 252 neurons, 140 windows);
the size tuning stays centred on the exact RF centre. ``--good-mrf``: only neurons whose 100% sparse-noise
fit is good. The macaque records already carry the published full-field result.

``--contrast`` 11 / 28 / 56 / 100 (Michelson) or mei (the dataset's MEI contrast, mei_contrast.json). Each search
goes to record gratings[<contrast>]; a numeric contrast also sets the record's "grating" (the one size tuning
uses unless told otherwise), the MEI-contrast search does not. Arrays: grating_responses_<contrast> (n_ori, n_sf,
n_phase), the response to every grating searched, with its grid (grating_oris_<contrast>,
grating_sfs_cpd_<contrast>, grating_phases_<contrast>), so orientation and SF tuning can be read off later.
"""
import numpy as np

from fu2026_letter_reply.common import cli
from fu2026_letter_reply.common.size_tuning import MICHELSON, preferred_grating
from fu2026_letter_reply.common.energy import energy_diameter
from fu2026_letter_reply.common.stimuli import disk

ap = cli.parser(__doc__)
ap.add_argument("--window", choices=("full_field", "rf", "gsf", "fixed", "mei"), default="full_field")
ap.add_argument("--window-deg", type=float, default=None, help="--window fixed: disk diameter in deg")
ap.add_argument("--window-contrast", default="100", help="--window gsf: the contrast whose GSF sets the disk")
ap.add_argument("--sf-min", type=float, default=None, help="cycles/deg; macaque default Luca's grid")
ap.add_argument("--sf-max", type=float, default=None)
ap.add_argument("--n-sf", type=int, default=21)
ap.add_argument("--sf-log", action="store_true", help="log-spaced spatial frequencies (default linear, as Luca)")
ap.add_argument("--contrast", default="11", choices=list(MICHELSON) + ["mei"])
ap.add_argument("--round-centre", action="store_true", help="window centred on the nearest pixel to the RF centre")
cli.add_good_mrf(ap)
args = ap.parse_args()
ds, twin = cli.dataset(args), cli.twin(args)
if args.species == "macaque" and args.sf_min is None:
    from fu2026_letter_reply.macaque import SFS_CPD as sfs
elif args.sf_min is None or args.sf_max is None:
    raise SystemExit("--sf-min / --sf-max are required for the mouse")
else:
    sfs = (np.geomspace if args.sf_log else np.linspace)(args.sf_min, args.sf_max, args.n_sf)
oris, phases = np.linspace(0, np.pi, 37)[:-1], np.linspace(0, 2 * np.pi, 37)[:-1]
if args.contrast == "mei":
    mc = ds.read_json("mei_contrast.json")
    if mc is None:
        raise SystemExit("run sizes.py first (mei_contrast.json)")
    amp = mc["amplitude"]
else:
    amp = twin.units.amplitude(MICHELSON[args.contrast])
recs = [ds.load(i, arrays=False) for i in cli.ids(ds, args)]
windows, centres, mei_window = None, {}, {}
if args.window != "full_field":
    windows = {}
    for r in recs:
        cx, cy = (round(r["rf"]["x"]), round(r["rf"]["y"])) if args.round_centre else (r["rf"]["x"], r["rf"]["y"])
        centres[r["index"]] = [float(cx), float(cy)]
        x0, y0 = twin.geometry.px_to_deg(cx, cy, px_origin=twin.px_origin)
        if args.window == "fixed" and args.window_deg is None:
            raise SystemExit("--window fixed needs --window-deg")
        diam = {"rf": lambda: r["rf"]["diameter_deg"], "fixed": lambda: args.window_deg,
                "gsf": lambda: r["size_tuning"][args.window_contrast]["gsf95"],
                "mei": lambda: energy_diameter(ds.load(r["id"])[1]["mei"], twin.geometry)}[args.window]()
        mei_window[r["index"]] = float(diam) if args.window == "mei" else None
        windows[r["index"]] = disk(twin.geometry, x0, y0, diam / 2)
n_windows = len({w.tobytes() for w in windows.values()}) if windows else 1
cli.log(f"{ds.name}: {len(recs)} neurons, {len(oris)} x {len(sfs)} x {len(phases)} gratings at contrast {args.contrast} "
        f"(amplitude {amp:.3f}), {args.window}, {n_windows} windows")
best = preferred_grating(twin, [r["index"] for r in recs], oris, sfs, phases, amp, windows=windows, keep_responses=True)
for r in recs:
    b = best[r["index"]]
    window = (f"gsf{args.window_contrast}" if args.window == "gsf" else f"disk{args.window_deg:g}deg" if args.window == "fixed"
              else f"mei{mei_window.get(r['index']) or 0:.1f}deg" if args.window == "mei" else args.window)
    g = dict(ori=b["ori"], sf_cpd=b["sf_cpd"], phase=b["phase"], contrast=args.contrast, amplitude=amp,
             michelson=twin.units.michelson(amp), window=window, window_centre_px=centres.get(r["index"]),
             response=b["response"])
    fields = dict(gratings=dict(r.get("gratings", {}), **{args.contrast: g}))
    if args.contrast != "mei":
        fields["grating"] = g
    c = args.contrast
    ds.update(r["id"], fields, {f"grating_responses_{c}": b["responses"].astype(np.float32), f"grating_oris_{c}": np.asarray(oris),
                                f"grating_sfs_cpd_{c}": np.asarray(sfs), f"grating_phases_{c}": np.asarray(phases)})
cli.log("done")
