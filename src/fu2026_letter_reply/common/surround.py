"""Analyses of an optimised surround, for any twin. Moved unchanged from the macaque scripts.

Notation: ``centre`` = MEI * mask (the "MEI" stimulus), ``composite`` = centre + surround as optimised,
``s`` = composite - centre. Modulation = R(composite) - R(centre). GSF diameters are in degrees around the
RF centre (pixel coordinates).
"""
import numpy as np

from fu2026_letter_reply.common import stimuli
from fu2026_letter_reply.common.orientation import dominant_angle, shares, split

ZONES = ("centre", "near", "far")
MATCHED_RMS = 0.10  # published surround RMS contrast (input units), both species
MIN_PX = 20


def surround_metrics(twin, idx, mei, mask, composites, rf_x, rf_y, gsfs):
    """Response, modulation and surround-alone response of each surround, the grey response, and per GSF
    (``gsfs``: {contrast: diameter}) the mask's coverage of the GSF disk and, per surround, the share of its
    contrast energy inside the disk and the share of the modulation kept when the surround inside the disk
    is grey (what run_neurons.py and posthoc_contrast.py computed).

    composites: {"facilitatory": image, "suppressive": image}. Returns (gray_response, masked_response,
    {kind: metrics}, {contrast: metrics}).
    """
    geo, gray = twin.geometry, twin.units.gray
    centre = mei * mask
    kinds = list(composites)
    imgs = [np.full_like(centre, gray), centre] + [composites[k] for k in kinds] + [gray + composites[k] - centre for k in kinds]
    R = twin.respond(np.stack(imgs), [idx])[:, 0]
    base = float(R[1])
    surrounds = {}
    for j, kind in enumerate(kinds):
        comp = float(R[2 + j])
        surrounds[kind] = dict(composite=comp, modulation=comp - base, modulation_pct=100 * (comp - base) / base,
                               surround_alone=float(R[2 + len(kinds) + j]))
    per_gsf = {}
    for c, g in gsfs.items():
        inside, outside = geo.disk(rf_x, rf_y, g), geo.beyond(rf_x, rf_y, g)
        Rk = twin.respond(np.stack([centre + (composites[k] - centre) * outside for k in kinds]), [idx])[:, 0]
        entry = dict(gsf95=g, coverage=geo.coverage(mask, rf_x, rf_y, g))
        for j, kind in enumerate(kinds):
            e = (composites[kind] - centre) ** 2
            entry[kind] = dict(energy_inside=float((e * inside).sum() / e.sum()),
                               kept_beyond=float((Rk[j] - base) / surrounds[kind]["modulation"]))
        per_gsf[c] = entry
    return float(R[0]), base, surrounds, per_gsf


def contrast_shares(img, zones, weight):
    e = img ** 2
    total = e.sum()
    out = {}
    for z, m in zones.items():
        ez, area = (e * m).sum(), (m * weight).sum()
        out[z] = dict(energy=float(ez / total), norm=float(np.sqrt(ez / total)),
                      rms=float(np.sqrt(ez / area)) if area > 0 else None)
    return out


def zone_analysis(twin, idx, mei, mask, composites, rf_x, rf_y, gsf_hi, gsf_lo):
    """Contrast energy and effect of each surround by GSF zone (surround_zones.py).

    composites: {"facilitatory": image, "suppressive": image}. Per zone: the modulation that zone alone
    produces with the MEI as a share of the full modulation, as optimised (effect), rescaled to the
    published RMS contrast over the zone's surround pixels (effect_matched), and rescaled so every zone
    has the near zone's energy at that RMS (effect_energy), clipped to the pixel range.
    """
    geo, u = twin.geometry, twin.units
    zones = geo.zones(rf_x, rf_y, gsf_hi, gsf_lo)
    centre = mei * mask
    res = dict(gsf_hi=gsf_hi, gsf_lo=gsf_lo, mei=contrast_shares(mei, zones, np.ones_like(mei)))
    for kind, comp in composites.items():
        s = comp - centre
        parts = [s * zones[z] for z in ZONES]
        areas = [(zones[z] * (1 - mask)).sum() for z in ZONES]
        ok = [a >= MIN_PX and (p ** 2).sum() > 0 for p, a in zip(parts, areas)]
        matched = [p * (MATCHED_RMS / np.sqrt((p ** 2).sum() / a)) if o else p for p, a, o in zip(parts, areas, ok)]
        e_ref = MATCHED_RMS ** 2 * areas[1]
        equal_e = [np.clip(centre + p * np.sqrt(e_ref / (p ** 2).sum()), u.pixel_min, u.pixel_max) if o and ok[1] else centre + p
                   for p, o in zip(parts, ok)]
        R = twin.respond(np.stack([centre, comp] + [centre + p for p in parts] + [centre + p for p in matched] + equal_e), [idx])[:, 0]
        mod = R[1] - R[0]
        res[kind] = dict(shares=contrast_shares(s, zones, 1 - mask),
                         effect={z: float((R[2 + i] - R[0]) / mod) for i, z in enumerate(ZONES)},
                         effect_matched={z: float((R[5 + i] - R[0]) / mod) if ok[i] else None for i, z in enumerate(ZONES)},
                         effect_energy={z: float((R[8 + i] - R[0]) / mod) if ok[i] and ok[1] else None for i, z in enumerate(ZONES)})
    return res


def zone_orientation(twin, idx, mei, mask, composites, rf_x, rf_y, gsf_hi, gsf_lo):
    """Orientation content of each surround within each zone, and what its iso-oriented part and the rest
    contribute there (surround_zones.py).

    Zones as ``zone_analysis``. The zone's part of the surround, s * zone, is split as ``orientation_analysis``
    splits the whole surround: iso-oriented (within ISO_HALF_WIDTH of the MEI's dominant orientation) and the
    rest. Per zone: spectral power shares (iso / oblique / orthogonal), and the modulation the zone's part, its
    iso part and the rest each produce with the MEI, as shares of the full surround's modulation (zone parts
    with almost no contrast give near-zero shares instead of unstable ratios). None for a zone with fewer than
    MIN_PX surround pixels or no contrast.
    """
    zones = twin.geometry.zones(rf_x, rf_y, gsf_hi, gsf_lo)
    centre = mei * mask
    theta = dominant_angle(mei)
    res = dict(theta=theta, gsf_hi=gsf_hi, gsf_lo=gsf_lo, mei=shares(centre, theta))
    for kind, comp in composites.items():
        s = comp - centre
        images, parts = [centre, comp], {}
        for z in ZONES:
            region = zones[z] * (1 - mask)
            sz = s * zones[z]
            if region.sum() < MIN_PX or not (sz ** 2).sum() > 0:
                parts[z] = None
                continue
            iso, rest = split(sz, theta, (zones[z] > 1e-3) * (1 - mask))  # crop to the zone, not weight by it twice
            parts[z] = (len(images), sz)
            images += [centre + sz, centre + iso, centre + rest]
        R = twin.respond(np.stack(images), [idx])[:, 0]
        mod = R[1] - R[0]
        res[kind] = {}
        for z in ZONES:
            if parts[z] is None:
                res[kind][z] = None
                continue
            i, sz = parts[z]
            res[kind][z] = dict(shares=shares(sz, theta), effect=float((R[i] - R[0]) / mod),
                                effect_iso=float((R[i + 1] - R[0]) / mod), effect_rest=float((R[i + 2] - R[0]) / mod))
    return res


SCALING_LEVELS = (0.2, 0.28, 0.4, 0.56, 0.8, 1.0)  # Michelson contrasts of the MEI's equal-RMS grating


def _weighted_sd(x, w):
    m = (x * w).sum() / w.sum()
    return float(np.sqrt((((x - m) ** 2) * w).sum() / w.sum()))


def contrast_scaling(twin, idx, mei, mask, composites, disks, scales):
    """The masked MEI and its surrounds scaled together around grey, as Fu et al.'s Suppl. Fig. S2e
    (contrast_scaling.py). ``disks``: {condition: disk image}; per condition the surround is set to grey inside
    the disk, as is ("blanked") and with what is left scaled back to the surround's contrast, its SD weighted
    by 1 - mask ("restored"). Every image is multiplied around grey by each of ``scales`` and shown unclipped
    (S2e: the model takes any input value) and clipped to the pixel range.

    composites: {"facilitatory": image, "suppressive": image}. Returns {"unclipped" | "clipped": [per scale:
    dict(scale, base, clipped_centre, <kind>=dict(full, clipped_surround, <condition>=dict(blanked,
    restored)))]}: base is the scaled MEI's response, modulations are in % of it, clipped_* the share of mask
    (surround) pixels outside the pixel range.
    """
    u = twin.units
    centre, sur_w = mei * mask, 1 - mask
    variants = {"base": centre}
    for kind, comp in composites.items():
        s = comp - centre
        variants[kind, "full"] = comp
        for cond, d in disks.items():
            b = s * (1 - d)
            gain = _weighted_sd(s, sur_w) / max(_weighted_sd(b, sur_w), 1e-12)
            variants[kind, cond, "blanked"] = centre + b
            variants[kind, cond, "restored"] = centre + gain * b
    labels = list(variants)
    scaled = np.stack([[u.gray + k * (variants[lab] - u.gray) for lab in labels] for k in scales])  # (S, L, H, W)
    out_of_range = (scaled < u.pixel_min) | (scaled > u.pixel_max)
    R = {"unclipped": twin.respond(scaled.reshape(-1, *centre.shape), [idx])[:, 0],
         "clipped": twin.respond(np.clip(scaled, u.pixel_min, u.pixel_max).reshape(-1, *centre.shape), [idx])[:, 0]}
    res = {}
    for mode, r in R.items():
        r = r.reshape(len(scales), len(labels))
        res[mode] = []
        for i, k in enumerate(scales):
            row = dict(zip(labels, r[i]))
            base = float(row["base"])
            pct = lambda lab: 100 * (float(row[lab]) - base) / base
            entry = dict(scale=float(k), base=base,
                         clipped_centre=float((out_of_range[i, 0] * mask).sum() / mask.sum()))
            for kind in composites:
                j = labels.index((kind, "full"))
                entry[kind] = dict(full=pct((kind, "full")),
                                   clipped_surround=float((out_of_range[i, j] * sur_w).sum() / sur_w.sum()),
                                   **{cond: dict(blanked=pct((kind, cond, "blanked")), restored=pct((kind, cond, "restored")))
                                      for cond in disks})
            res[mode].append(entry)
    return res


SURROUND_PHASES = np.arange(4) * np.pi / 2  # surround grating phase relative to the centre's


def grating_surrounds(twin, idx, x_deg, y_deg, ori, sf_cpd, amp_centre, amps_surround, d_centre, outers, phases):
    """The Letter's control (grating_surrounds.py): the preferred grating in a disk of diameter ``d_centre``,
    alone and with an iso- or ortho-oriented grating annulus from the disk's edge to each of ``outers``
    ({name: diameter, None = the image border}), at each of ``amps_surround`` ({name: amplitude}). The centre
    takes the best of ``phases``; the surround keeps that phase plus SURROUND_PHASES (iso at offset 0 continues
    the centre). Also the annulus alone, and grey.

    Returns dict(grey, centre, phase, <outer>=dict(<amp>=dict(iso=[%], ortho=[%], iso_alone=[response],
    ortho_alone=[response]))), modulations in % of the centre response, one per SURROUND_PHASES.
    """
    geo, u = twin.geometry, twin.units
    r0 = d_centre / 2
    inner = stimuli.disk(geo, x_deg, y_deg, r0)
    R = twin.respond(np.stack([u.gray + amp_centre * inner * stimuli.grating(geo, ori, sf_cpd, p) for p in phases]), [idx])[:, 0]
    p0 = float(phases[int(np.argmax(R))])
    centre = u.gray + amp_centre * inner * stimuli.grating(geo, ori, sf_cpd, p0)
    images, keys = [np.full_like(centre, u.gray), centre], []
    for name, outer in outers.items():
        ring = stimuli.annulus(geo, x_deg, y_deg, r0, np.inf if outer is None else outer / 2)
        for amp_name, amp in amps_surround.items():
            for o_name, o in (("iso", ori), ("ortho", ori + np.pi / 2)):
                for dp in SURROUND_PHASES:
                    s = amp * ring * stimuli.grating(geo, o, sf_cpd, p0 + dp)
                    images += [centre + s, u.gray + s]
                    keys.append((name, amp_name, o_name))
    R = twin.respond(np.stack(images), [idx])[:, 0]
    grey, base = float(R[0]), float(R[1])
    res = dict(grey=grey, centre=base, phase=p0)
    for i, (name, amp_name, o_name) in enumerate(keys):
        e = res.setdefault(name, {}).setdefault(amp_name, {})
        e.setdefault(o_name, []).append(100 * (float(R[2 + 2 * i]) - base) / base)
        e.setdefault(f"{o_name}_alone", []).append(float(R[3 + 2 * i]))
    return res


def restricted(twin, idxs, meis, masks, rf_xy, gsfs, objective):
    """Surrounds re-optimised with the species' published settings, outside both the MEI mask and a grey
    disk of diameter ``gsfs[i]`` around each RF centre (restricted_surrounds.py).

    Returns composites, responses and the allowed fraction of the surround per neuron.
    """
    geo = twin.geometry
    allowed = [(1 - m) * (1 - geo.disk(x, y, g)) for m, (x, y), g in zip(masks, rf_xy, gsfs)]
    full, resp = twin.optimize_surrounds(idxs, meis, masks, allowed=allowed, objective=objective)
    frac = [float(a.sum() / (1 - m).sum()) for a, m in zip(allowed, masks)]
    return full, resp, frac


def orientation_analysis(twin, idx, mei, mask, composites):
    """Orientation content of the MEI and the surrounds relative to the MEI's dominant orientation, and the
    effect of each surround's iso-oriented part and of the rest (orientation_content.py)."""
    centre = mei * mask
    theta = dominant_angle(mei)
    out = dict(theta=theta, mei=shares(centre, theta))
    for kind, full in composites.items():
        s = full - centre
        iso, rest = split(s, theta, 1 - mask)
        R = twin.respond(np.stack([centre, full, centre + iso, centre + rest]), [idx])[:, 0]
        mod = R[1] - R[0]
        out[kind] = dict(shares=shares(s, theta), effect_iso=float((R[2] - R[0]) / mod), effect_rest=float((R[3] - R[0]) / mod))
    return out


ALONE_PHASES = np.linspace(0, 2 * np.pi, 5)[:-1]


def _matched(x, region, target):
    """x confined to ``region`` and scaled to the weighted SD ``target`` there."""
    x = x * region
    m = (x * region).sum() / region.sum()
    sd = float(np.sqrt((((x - m) ** 2) * region).sum() / region.sum()))
    return x * (target / sd) if sd > 0 else x


def surround_alone(twin, idx, mei, mask, composites, x0, y0, disks, ori, sf_cpd, rng, n_draws=10):
    """The optimised surround presented alone, on grey, without the MEI: the Letter's Fig. S1h control.

    composites: {"facilitatory": image, "suppressive": image}; disks: {name: diameter in deg} on (x0, y0), in
    degrees from the image centre (twin.px_origin convention already applied). For each surround: the whole
    surround alone, and its part beyond each disk alone. As content controls, the facilitatory surround's part
    beyond each disk is replaced by phase scrambles (``n_draws``) and by an iso-oriented grating (``ori``,
    ``sf_cpd``, ALONE_PHASES) of the same RMS over the same region, also alone. Every entry gives the response
    and the drive above grey as a share of the masked MEI's drive above grey. Responses are clipped to the
    pixel range like every other stimulus.
    """
    geo, u = twin.geometry, twin.units
    centre = mei * mask
    grey = np.full_like(centre, u.gray)
    images, labels = [grey, centre], [("grey", None), ("centre", None)]
    s = {k: v - centre for k, v in composites.items()}
    for kind in composites:
        images.append(grey + s[kind])
        labels.append((kind, "full"))
    for name, diam in disks.items():
        if diam is None or not np.isfinite(diam):
            continue
        beyond = 1 - stimuli.disk(geo, x0, y0, diam / 2)
        region = (1 - mask) * beyond
        for kind in composites:
            images.append(grey + s[kind] * beyond)
            labels.append((kind, name))
        if region.sum() < MIN_PX:
            continue
        outer = s["facilitatory"] * beyond
        m = (outer * region).sum() / region.sum()
        target = float(np.sqrt((((outer - m) ** 2) * region).sum() / region.sum()))
        spec = np.fft.fft2(outer)
        for _ in range(n_draws):
            scr = np.real(np.fft.ifft2(np.abs(spec) * np.exp(2j * np.pi * rng.random(spec.shape))))
            images.append(grey + _matched(scr, region, target))
            labels.append(("scrambled", name))
        for ph in ALONE_PHASES:
            images.append(grey + _matched(stimuli.grating(geo, ori, sf_cpd, ph), region, target))
            labels.append(("grating_iso", name))
    images = np.clip(np.stack(images), u.pixel_min, u.pixel_max)
    R = twin.respond(images, [idx])[:, 0]
    g, c = float(R[0]), float(R[1])
    drive = c - g
    out = dict(grey=g, centre=c, disks={k: v for k, v in disks.items()}, alone={})
    for i, (kind, cond) in enumerate(labels):
        if cond is None:
            continue
        out["alone"].setdefault(kind, {}).setdefault(cond, []).append(
            dict(response=float(R[i]), share=float((R[i] - g) / drive) if drive != 0 else float("nan")))
    for kind in composites:  # the single-stimulus entries unwrapped
        out["alone"][kind] = {cond: v[0] for cond, v in out["alone"][kind].items()}
    return out


CENTRE_SCALES = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def centre_contrast(twin, idx, mei, mask, composites, disks, scales=CENTRE_SCALES):
    """Surround modulation as a function of the centre's contrast with the surround held as optimised: the masked MEI
    multiplied around grey by each factor in ``scales``, each surround (composite - centre) added unchanged, whole and
    blanked inside each disk ({name: soft disk image}). Images are clipped to the pixel range (the share of clipped
    pixels is recorded). Per scale: the response to the scaled centre (base), the grey response, and per surround the
    modulation (%) of each condition plus the same in units of the centre's drive above grey."""
    u = twin.units
    centre = mei * mask
    s = {k: v - centre for k, v in composites.items()}
    images, labels = [np.full_like(centre, u.gray)], [(None, "grey", None)]
    for k in scales:
        c = u.gray + k * (centre - u.gray)
        images.append(c)
        labels.append((k, "base", None))
        for kind in composites:
            images.append(c + s[kind])
            labels.append((k, kind, "full"))
            for name, d in disks.items():
                images.append(c + s[kind] * (1 - d))
                labels.append((k, kind, name))
    stack = np.stack(images)
    clipped = ((stack < u.pixel_min) | (stack > u.pixel_max)).mean(axis=(1, 2))
    R = twin.respond(np.clip(stack, u.pixel_min, u.pixel_max), [idx])[:, 0]
    grey = float(R[0])
    out = {}
    for k in scales:
        i_base = labels.index((k, "base", None))
        base = float(R[i_base])
        e = dict(base=base, grey=grey, clipped=float(clipped[i_base]))
        for kind in composites:
            e[kind] = {}
            for i, (kk, kd, cond) in enumerate(labels):
                if kk == k and kd == kind:
                    e[kind][cond] = dict(modulation_pct=float(100 * (R[i] - base) / base),
                                         drive_units=float((R[i] - base) / (base - grey)) if base != grey else float("nan"),
                                         clipped=float(clipped[i]))
        out[f"{k:g}"] = e
    return out
