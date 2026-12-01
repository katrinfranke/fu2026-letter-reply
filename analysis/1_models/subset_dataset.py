"""Copy some neurons of a dataset into a new dataset (the main sample's draw, the evaluator copies, tests).

    python analysis/1_models/subset_dataset.py --species mouse --dataset 26865-5-17_fu_top75 --to 26865-5-17_fu_top75_n150_slope --seed 0 --fresh [--n 150]
    python analysis/1_models/subset_dataset.py --species mouse --dataset D --to D_seedsib --copy-files mei_contrast.json size_comparison.json ...

``--n`` neurons drawn at random (``--seed``) or ``--ids``. ``--fresh`` keeps only what the front end made
(model quality, MEI, mask, surrounds, sizes and the masks they come from), so every shared step reruns from scratch.
Dataset-level files ``--copy-files`` (default mei_contrast.json) are copied when the source has them; the evaluator
copies (``<dataset>_seedsib``) take the paper model's size_comparison, size_tuning_fits, summation_rule and energy_sizes
along (the original run_fu_sibling.sh copied those four with cp after this script).
"""
import shutil

import numpy as np

from fu2026_letter_reply.common import cli
from fu2026_letter_reply.common.records import Dataset

KEEP_FIELDS = ("id", "species", "index", "unit_id", "model", "mei", "surrounds", "sizes", "mei_params")
KEEP_ARRAYS = ("mei", "mask", "facilitatory", "suppressive", "facilitatory_mask", "suppressive_mask",
               "facilitatory_composite_mask", "suppressive_composite_mask", "contrast_matched_mei")

ap = cli.parser(__doc__)
ap.add_argument("--to", required=True)
ap.add_argument("--n", type=int, default=None)
ap.add_argument("--ids", nargs="*", default=None)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--good-rf", action="store_true", help="draw only neurons whose record has a good RF fit")
ap.add_argument("--fresh", action="store_true")
ap.add_argument("--copy-files", nargs="*", default=["mei_contrast.json"], help="dataset-level files copied along")
args = ap.parse_args()
src = cli.dataset(args)
ids = src.ids()
if args.good_rf:
    ids = [i for i in ids if src.load(i, arrays=False).get("rf", {}).get("good")]
if args.ids:
    ids = [i for i in args.ids if i in ids]
elif args.n:
    ids = sorted(np.random.default_rng(args.seed).choice(ids, args.n, replace=False).tolist())
dst = Dataset(src.species, args.to)
if dst.records.exists():
    shutil.rmtree(dst.records)
for nid in ids:
    rec, arr = src.load(nid)
    rec = {k: v for k, v in rec.items() if k in KEEP_FIELDS} if args.fresh else dict(rec)
    rec["dataset"] = dst.name
    arrays = {k: arr[k] for k in arr.files if not args.fresh or k in KEEP_ARRAYS}
    dst.save(rec, arrays)
for name in args.copy_files:
    if src.input(name).exists():
        shutil.copy(src.input(name), dst.path(name))
dst.write_json("subset.json", dict(source=src.name, ids=ids, fresh=args.fresh, seed=args.seed))
cli.log(f"{len(ids)} neurons {src.name} -> {dst.name}: {' '.join(ids)}")
