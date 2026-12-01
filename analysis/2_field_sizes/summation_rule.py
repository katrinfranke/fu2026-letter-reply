"""Per-neuron summation fields of one dataset (common.hybrid.dataset_rule): summation_rule.json.

    python analysis/2_field_sizes/summation_rule.py --species mouse --dataset 26865-5-17_fu_top75_n150_slope_mrf_gsf

The slope rule of the main text ("slope" = sRF_low at the MEI's contrast, "slope100" = sRF_high at 100%),
SI at 100% ("si100", the peak / no-peak split) and at MEI contrast, and the supplementary fitted 95% point, fitted
peak and hybrid rule, which other scripts still read (surround_outside_gsf.py, surround_alone.py, energy_sizes.py), so
the file keeps the original's fields. Recomputed from the records' size-tuning curves and size_comparison.json
(``refresh``). CPU only.
"""
from fu2026_letter_reply.common import cli
from fu2026_letter_reply.common.hybrid import dataset_rule

ap = cli.parser(__doc__)
args = ap.parse_args()
ds = cli.dataset(args)
if args.species == "macaque":
    from fu2026_letter_reply.macaque import GEOMETRY
else:
    from fu2026_letter_reply.mouse import GEOMETRY
print(len(dataset_rule(ds, GEOMETRY, refresh=True)), "neurons")
