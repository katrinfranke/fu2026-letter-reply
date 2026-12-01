"""MEI centre + iso grating in the facilitatory surround's footprint at the CENTRE's phase.

    python analysis/4_surround_controls/mei_grating_centre_phase.py --species mouse \
        --dataset 26865-5-17_fu_top75_n150_slope_mrf_gsf_seedsib

Companion to mei_grating_surrounds.py --region hull85 (MEI centre, iso / ortho grating in the footprint, 4 absolute
phases). Here the iso grating takes the phase of the neuron's optimal centre grating: the phase (best of 36) at which
the preferred grating inside the MEI mask drives the neuron most, as stored by grating_centre_footprint.py
(grating_centre_footprint_hull85.json, "centre_phase"). So the surround grating is the continuation of the optimal
centre grating, placed around the MEI.
  iso        preferred grating (size_tuning["mei"]: orientation, SF) at the centre phase, in the footprint = closed
             energy hull of the MEI + facilitatory composite (0.85) x (1 - MEI mask), at the facilitatory surround's RMS
  iso_shift  the same grating shifted by 90 / 180 / 270 deg of phase (phase-break controls)
Modulation = change of the masked-MEI response (%); *_alone = the grating alone as a share of the MEI's drive above grey.
Ortho stays as in mei_grating_surrounds_hull85.json (mean of 4 phases). Images clipped to the pixel range.
Writes mei_grating_surrounds_hull85_centrephase.json (nothing is overwritten).
"""
import numpy as np

from fu2026_letter_reply.common import cli, stimuli
from fu2026_letter_reply.common.energy import energy_hull
from fu2026_letter_reply.common.surround import _matched
from fu2026_letter_reply.common.units import mei_rms_contrast

SHIFTS = np.array([0.0, 0.5, 1.0, 1.5]) * np.pi

ap = cli.parser(__doc__)
args = ap.parse_args()
ds, twin = cli.dataset(args), cli.twin(args)
g, u = twin.geometry, twin.units
comp = ds.read_json("size_comparison.json")["neurons"]
phases = ds.read_json("grating_centre_footprint_hull85.json")["neurons"]
out = {}
for n, nid in enumerate(comp):
    if nid not in phases:
        continue
    r, a = ds.load(nid)
    mei, mask = a["mei"], a["mask"]
    centre = mei * mask
    grey = np.full_like(centre, u.gray)
    st = r["size_tuning"]["mei"]
    sur = a["facilitatory"] - centre
    region = energy_hull(a["facilitatory"], mask).astype(float) * (1 - mask)
    target = mei_rms_contrast(sur, region)
    ph0 = float(phases[nid]["centre_phase"])
    images = [grey, centre]
    for s_ in SHIFTS:
        s = _matched(stimuli.grating(g, st["ori"], st["sf_cpd"], ph0 + s_), region, target)
        images += [centre + s, grey + s]
    R = twin.respond(np.clip(np.stack(images), u.pixel_min, u.pixel_max), [r["index"]])[:, 0]
    gr, base = float(R[0]), float(R[1])
    mod = [100 * (float(R[2 + 2 * i]) - base) / base if base else float("nan") for i in range(len(SHIFTS))]
    alone = [float((R[3 + 2 * i] - gr) / (base - gr)) if base != gr else float("nan") for i in range(len(SHIFTS))]
    out[nid] = dict(grey=gr, centre=base, centre_phase=ph0, target=target, region_px=float(region.sum()),
                    iso=mod[0], iso_shift=mod[1:], iso_alone=alone[0], iso_shift_alone=alone[1:],
                    optimised=r["surrounds"]["facilitatory"]["modulation_pct"])
    if (n + 1) % 50 == 0:
        cli.log(f"{n + 1}/{len(comp)}")
ds.write_json("mei_grating_surrounds_hull85_centrephase.json",
              dict(region="hull85", phase="centre (grating_centre_footprint_hull85.json)", neurons=out))
iso = np.array([o["iso"] for o in out.values()])
shift = np.array([np.mean(o["iso_shift"]) for o in out.values()])
cli.log(f"{ds.name}: n {len(out)}, iso at the centre phase {np.nanmedian(iso):+.1f}% (>0 in {100 * np.nanmean(iso > 0):.0f}%), "
        f"shifted {np.nanmedian(shift):+.1f}%, optimised {np.nanmedian([o['optimised'] for o in out.values()]):+.1f}%")
