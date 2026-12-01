"""Sparse-noise RF (minimum response field) of every neuron at one contrast, into its record.

    python analysis/2_field_sizes/rf_mapping.py --species macaque --dataset D --contrast 100 --primary
    python analysis/2_field_sizes/rf_mapping.py --species macaque --dataset D --contrast mei
    python analysis/2_field_sizes/rf_mapping.py --species mouse --dataset D --contrast 100 --primary --dot-px 4

One square dot of ``dot_px`` pixels per image, bright or dark, on the middle of the pixel range; bright and
dark dots pooled in one map, then the 2-D Gaussian fit (diameter 3 SD, Fu et al.'s 1.5-SD border).
  --pooling abs    (default) the sum of |response change| over both polarities: any modulation counts
                   (fu2026_letter_reply.common.rf.pool_map); the fits of the signed sum and of the bright and dark
                   maps alone go to mrf[<contrast>]["alternatives"], every dot's response to dot_responses_<contrast>
  --pooling signed Luca's map: response changes summed with their sign, so opposite responses to bright and
                   dark dots cancel (the only pooling for --design random)
  --design all     every position and polarity once (default): the twin is deterministic, so this is the
                   expected value of Luca's random map, without its sampling noise (macaque 16,200 images)
  --design random  ``--n-dots`` random dots, Luca's generator (200,000 in his pipeline), to reproduce his maps
  --contrast 100   dots at the pixel extremes, white and black: Luca's published map (100% Michelson)
  --contrast mei   dots at the dataset's MEI contrast (mei_contrast.json from sizes.py) around the background
Each contrast's fit goes to record mrf[<contrast>] and its map to dot_map_<contrast>; ``--primary`` also makes
it the record's "rf", which centres the grating search and the size tuning. Macaque default dot: 4 px (Luca).
"""
import numpy as np

from fu2026_letter_reply.common import cli
from fu2026_letter_reply.common.rf import POOLINGS, fit_rf, pool_map, sparse_noise_maps, sparse_noise_responses

ap = cli.parser(__doc__)
ap.add_argument("--contrast", choices=("100", "mei"), default="100")
ap.add_argument("--primary", action="store_true")
ap.add_argument("--dot-px", type=int, default=None, help="macaque default 4 (Luca); required for the mouse")
ap.add_argument("--design", choices=("all", "random"), default="all")
ap.add_argument("--n-dots", type=int, default=200000, help="--design random only")
ap.add_argument("--pooling", choices=("abs", "signed"), default="abs")
ap.add_argument("--batch", type=int, default=200)
args = ap.parse_args()
if args.design == "random" and args.pooling != "signed":
    raise SystemExit("--design random gives the signed map only (--pooling signed)")
if args.dot_px is None:
    if args.species != "macaque":
        raise SystemExit("--dot-px is required for the mouse")
    args.dot_px = 4
ds, twin = cli.dataset(args), cli.twin(args)
if args.contrast == "100":
    amp = None  # half the pixel range: white and black dots
else:
    mc = ds.read_json("mei_contrast.json")
    if mc is None:
        raise SystemExit("run sizes.py first (mei_contrast.json)")
    amp = mc["amplitude"]
recs = [ds.load(i, arrays=False) for i in ds.ids()]
n_images = args.n_dots if args.design == "random" else None
cli.log(f"{ds.name}: mapping {len(recs)} neurons, {args.design} dots of {args.dot_px} px"
        + (f" ({args.n_dots})" if n_images else "") + f", contrast {args.contrast}"
        + ("" if amp is None else f" (amplitude {amp:.3f} around the mid-range background)") + f", {args.pooling} pooling")
idxs = [r["index"] for r in recs]
if args.design == "random":
    maps, responses = sparse_noise_maps(twin, idxs, dot_px=args.dot_px, design="random", n_dots=args.n_dots,
                                        batch=args.batch, amplitude=amp), {}
else:
    responses = sparse_noise_responses(twin, idxs, dot_px=args.dot_px, batch=args.batch, amplitude=amp)
    maps = {i: pool_map(R, args.dot_px, args.pooling) for i, R in responses.items()}


def fit(m):
    f = fit_rf(m, twin.geometry)
    return dict(f, good=bool(f["fit_err"] < 0.2))


for r in recs:
    rf = fit(maps[r["index"]])
    full = (twin.units.pixel_max - twin.units.pixel_min) / 2
    rf.update(dot_px=args.dot_px, design=args.design, n_dots=n_images, pooling=args.pooling, contrast=args.contrast,
              amplitude=full if amp is None else amp, michelson=1.0 if amp is None else amp / full)
    arrays = {f"dot_map_{args.contrast}": maps[r["index"]]}
    if responses:
        R = responses[r["index"]]
        rf["alternatives"] = {p: fit(pool_map(R, args.dot_px, p)) for p in POOLINGS if p != args.pooling}
        arrays[f"dot_responses_{args.contrast}"] = R.astype(np.float32)
    fields = dict(mrf=dict(r.get("mrf", {}), **{args.contrast: rf}))
    if args.primary:
        fields["rf"] = rf
    ds.update(r["id"], fields, arrays)
fits = [ds.load(i, arrays=False)["mrf"][args.contrast] for i in ds.ids()]
good = [f["diameter_deg"] for f in fits if f["good"]]
cli.log(f"done: {len(good)} of {len(fits)} good fits" + (f", median diameter {np.median(good):.2f} deg" if good else ""))
