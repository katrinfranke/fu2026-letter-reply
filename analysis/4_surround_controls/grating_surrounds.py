"""The Letter's grating control: a grating centre the size of the MEI with iso- or ortho-oriented grating surrounds
the size of the optimised surrounds, at the MEI's and the surround's contrast.

    python analysis/4_surround_controls/grating_surrounds.py --species macaque --dataset fu2026_v1_mrf_gsf
    python analysis/4_surround_controls/grating_surrounds.py --species mouse --dataset 26865-5-17_fu_top75_n150_slope_mrf_gsf_seedsib

The Letter: "iso-oriented gratings matched in size and contrast to the MEI center and surround stimuli would have
produced facilitation in the majority of real neurons, due to encroachment of the surround gratings on the SF".
Fu et al. tested this in the mouse model only (Suppl. Fig. S7e: 15% Michelson, surround sizes comparable to the
synthesised surrounds); their macaque test (Fig. 4E) used a GSF centre, a 0.23-deg moat and a full-field surround.

Every neuron in size_comparison.json (common.surround.grating_surrounds). Centre: the grating preferred at MEI
contrast (size_tuning["mei"]), in a hard disk of the MEI's equal-area diameter on the size-tuning centre, at the
neuron's own MEI contrast (the equal-RMS amplitude of its masked MEI), best of 36 phases. Surround: the same
grating ("iso"; at the centre's phase it continues the centre) or turned 90 deg ("ortho"), 4 phases, in the
annulus from the disk's edge to the equal-area diameter of the MEI + facilitatory composite ("surround") or to
the image border ("full"); at the facilitatory surround's own contrast (the equal-RMS amplitude of its SD
weighted by 1 - mask, "matched") or at the centre's ("centre"). Writes grating_surrounds.json, with the
optimised surrounds' modulation for comparison.
"""
import numpy as np

from fu2026_letter_reply.common import cli
from fu2026_letter_reply.common.size_tuning import PHASES_36
from fu2026_letter_reply.common.surround import grating_surrounds
from fu2026_letter_reply.common.units import equal_rms_amplitude, mei_rms_contrast

ap = cli.parser(__doc__)
args = ap.parse_args()
ds, twin = cli.dataset(args), cli.twin(args)
g = twin.geometry
comp = ds.read_json("size_comparison.json")["neurons"]
out = {}
for n, nid in enumerate(comp):
    r, a = ds.load(nid)
    x0, y0 = g.px_to_deg(r["rf"]["x"], r["rf"]["y"], px_origin=twin.px_origin)
    st = r["size_tuning"]["mei"]
    sur = a["facilitatory"] - a["mei"] * a["mask"]
    amp_c = equal_rms_amplitude(mei_rms_contrast(a["mei"], a["mask"]))
    amps = dict(matched=equal_rms_amplitude(mei_rms_contrast(sur, 1 - a["mask"])), centre=amp_c)
    res = grating_surrounds(twin, r["index"], x0, y0, st["ori"], st["sf_cpd"], amp_c, amps, r["sizes"]["mei"],
                            dict(surround=r["sizes"]["facilitatory"], full=None), PHASES_36)
    out[nid] = dict(res, amp_centre=amp_c, amps_surround=amps, d_centre=r["sizes"]["mei"], d_surround=r["sizes"]["facilitatory"],
                    optimised={k: r["surrounds"][k]["modulation_pct"] for k in ("facilitatory", "suppressive")})
    if (n + 1) % 50 == 0:
        cli.log(f"{n + 1}/{len(comp)}")
ds.write_json("grating_surrounds.json", dict(neurons=out))
for outer in ("surround", "full"):
    for amp in ("matched", "centre"):
        iso = np.array([o[outer][amp]["iso"][0] for o in out.values()])
        ortho = np.array([np.mean(o[outer][amp]["ortho"]) for o in out.values()])
        cli.log(f"{ds.name} {outer}/{amp}: iso {np.median(iso):+.1f}% (facilitates in {100 * np.mean(iso > 0):.0f}%), "
                f"ortho {np.median(ortho):+.1f}% ({100 * np.mean(ortho > 0):.0f}%)")
cli.log(f"{ds.name} optimised facilitatory {np.median([o['optimised']['facilitatory'] for o in out.values()]):+.1f}%")
