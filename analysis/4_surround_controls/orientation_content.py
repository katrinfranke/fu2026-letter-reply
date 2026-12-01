"""Orientation content of the MEI and the optimised surrounds, and which orientations facilitate
(fu2026_letter_reply.common.surround.orientation_analysis). Writes orientation_content.json.

    python analysis/4_surround_controls/orientation_content.py --species macaque

The baseline that a pure RF fringe gives (the Letter's Model A through the same pipeline) is in
scripts/macaque/calibrate_model_a.py.
"""
from fu2026_letter_reply.common import cli
from fu2026_letter_reply.common.surround import orientation_analysis

args = cli.parser(__doc__).parse_args()
ds, twin = cli.dataset(args), cli.twin(args)
out = {}
ids = ds.ids()
for k, nid in enumerate(ids, 1):
    rec, a = ds.load(nid)
    out[nid] = dict(good_rf=rec["rf"]["good"], **orientation_analysis(
        twin, rec["index"], a["mei"], a["mask"], {"facilitatory": a["facilitatory"], "suppressive": a["suppressive"]}))
    if k % 25 == 0 or k == len(ids):
        cli.log(f"{k}/{len(ids)}")
ds.write_json("orientation_content.json", out)
cli.log(f"{len(out)} neurons -> {ds.root / 'orientation_content.json'}")
