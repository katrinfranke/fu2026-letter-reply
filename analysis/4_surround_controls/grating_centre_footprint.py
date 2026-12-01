"""The optimal grating in the MEI's place, extended into the facilitatory surround's footprint.

    python analysis/4_surround_controls/grating_centre_footprint.py --species macaque --dataset fu2026_v1_slope_mrf_gsf

Companion to mei_grating_surrounds.py (MEI centre + grating in the footprint, whose phase is not aligned with the
MEI). Here the centre is itself a grating, so the iso surround can continue it without a phase break:
  centre     the neuron's preferred grating at MEI contrast (size_tuning["mei"]: orientation, SF) inside Fu et al.'s MEI
             mask, scaled to the masked MEI's RMS (mei_rms_contrast), at the best of 36 phases (max response)
  iso        the same grating, same phase, continued into the footprint = closed energy hull of the MEI + facilitatory
             composite (common.energy.energy_hull, 0.85) x (1 - MEI mask), at the facilitatory surround's RMS there
  iso_shift  iso surround shifted by 90 / 180 / 270 deg of phase relative to the centre (phase-break controls)
  ortho      the grating turned 90 deg in the footprint, 4 phases
Change = response / centre-alone response - 1 (%); the MEI + optimized facilitatory surround's change (vs the MEI
alone) from the records for comparison. Images clipped to the pixel range.
Writes grating_centre_footprint_hull85.json.
"""
import numpy as np

from fu2026_letter_reply.common import cli, stimuli
from fu2026_letter_reply.common.energy import energy_hull
from fu2026_letter_reply.common.size_tuning import PHASES_36
from fu2026_letter_reply.common.surround import _matched
from fu2026_letter_reply.common.units import mei_rms_contrast

SHIFTS = np.array([0.5, 1.0, 1.5]) * np.pi
ORTHO_PHASES = np.arange(4) * np.pi / 2

ap = cli.parser(__doc__)
args = ap.parse_args()
ds, twin = cli.dataset(args), cli.twin(args)
g, u = twin.geometry, twin.units
comp = ds.read_json("size_comparison.json")["neurons"]
clip = lambda x: np.clip(x, u.pixel_min, u.pixel_max)  # noqa: E731
out = {}
for n, nid in enumerate(comp):
    r, a = ds.load(nid)
    mask = a["mask"]
    centre_mei = a["mei"] * mask
    sur = a["facilitatory"] - centre_mei
    region = energy_hull(a["facilitatory"], mask).astype(float) * (1 - mask)
    t_c, t_s = mei_rms_contrast(a["mei"], mask), mei_rms_contrast(sur, region)
    st = r["size_tuning"]["mei"]
    grey = np.full_like(mask, u.gray)
    # best centre phase
    cents = [u.gray + _matched(stimuli.grating(g, st["ori"], st["sf_cpd"], ph), mask, t_c) for ph in PHASES_36]
    Rc = twin.respond(clip(np.stack([grey] + cents)), [r["index"]])[:, 0]
    k = int(np.argmax(Rc[1:]))
    ph0, base, gr = float(PHASES_36[k]), float(Rc[1 + k]), float(Rc[0])
    centre = cents[k]
    imgs, keys = [], []
    for name, o, ph in [("iso", st["ori"], ph0)] + [("iso_shift", st["ori"], ph0 + s) for s in SHIFTS] + \
                       [("ortho", st["ori"] + np.pi / 2, p) for p in ORTHO_PHASES]:
        imgs.append(clip(centre + _matched(stimuli.grating(g, o, st["sf_cpd"], ph), region, t_s)))
        keys.append(name)
    R = twin.respond(np.stack(imgs), [r["index"]])[:, 0]
    res = dict(grey=gr, centre=base, centre_phase=ph0, centre_phase_curve=[float(x) for x in Rc[1:]], targets=dict(centre=t_c, surround=t_s),
               region_px=float(region.sum()), optimised=r["surrounds"]["facilitatory"]["modulation_pct"])
    for name, v in zip(keys, R):
        res.setdefault(name, []).append(100 * (float(v) - base) / base if base else float("nan"))
    out[nid] = res
    if (n + 1) % 50 == 0:
        cli.log(f"{n + 1}/{len(comp)}")
ds.write_json("grating_centre_footprint_hull85.json", dict(region="hull85", neurons=out))
iso = np.array([o["iso"][0] for o in out.values()])
shift = np.array([np.mean(o["iso_shift"]) for o in out.values()])
ortho = np.array([np.mean(o["ortho"]) for o in out.values()])
cli.log(f"{ds.name}: iso continued {np.median(iso):+.1f}% (>0 in {100 * np.mean(iso > 0):.0f}%), iso phase-shifted {np.median(shift):+.1f}%, "
        f"ortho {np.median(ortho):+.1f}% ({100 * np.mean(ortho > 0):.0f}%); optimised {np.median([o['optimised'] for o in out.values()]):+.1f}%")
