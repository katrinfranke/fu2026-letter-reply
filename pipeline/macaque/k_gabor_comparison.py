"""Panel k, Gabor comparison: what facilitatory surround would a Gabor fitted to the MEI get?

    python pipeline/macaque/k_gabor_comparison.py [--neurons n003 n122 n185 n089] [--twin]

Per macaque neuron of panel k (Fu et al.'s Fig. 4 model, shipped twin; records of fu2026_v1_slope_mrf_gsf):
  1. a Gabor (anisotropic Gaussian envelope x cosine) is fitted to the neuron's MEI (unmasked, least squares, several
     starts);
  2. the Gabor becomes the filter of a linear-nonlinear neuron as Coen-Cagli et al.'s Model A: mean-subtracted, peak 1,
     response = ELU(<filter, image>) + 1 (no surround mechanism);
  3. Fu et al.'s surround optimization is run for this Gabor neuron around the SAME center (the neuron's masked MEI,
     the neuron's mask), with the settings of the macaque surrounds (surround SD 0.10, step 10, gradient blur 3, 1,000
     iterations; surround_opt.optimize_surrounds).
The Gabor neuron's surround shows what the fringe of a Gabor-like center RF predicts; the model neuron's own facilitatory
surround is the one in panel k. Numbers per neuron: fit quality, the Gabor neuron's drive facilitation by its own
surround and by the model neuron's surround (100 * surround drive / center drive), the off-orientation share of both
surrounds (energy more than 45 deg from the MEI's orientation, as k_ortho_candidates.py), their pattern correlation
outside the mask, and with --twin the model neuron's response to the Gabor neuron's surround.
The Gabor filter is balanced under its envelope by default (--balance envelope; 'canvas' = the Letter's recipe).
Writes results/macaque/k_gabor_comparison<tag>.{json,npz} (the original's preview sheet, panel_k_gabor_preview<tag>, is cut). The letter:
``--twin`` (Fig. S1k, 4 neurons) and ``--twin --centre gabor --neurons n003 n185 n089 --tag _gaborcentre`` (Fig. 1j).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fu2026_letter_reply.macaque import sets as M3  # noqa: E402
from k_ortho_candidates import orient_energy  # noqa: E402
from fu2026_letter_reply.paths import results  # noqa: E402

K_MACAQUE = ["n003", "n122", "n185", "n089"]  # panel k (final_figure_ab.K_MACAQUE)


def gabor_image(p, shape):
    """Gabor with centre (x0, y0) px, envelope SDs along / across the carrier (px), bar orientation theta (rad),
    spatial frequency f (cycles / px), phase, amplitude and offset."""
    x0, y0, sa, sb, th, f, ph, amp, off = p
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(float)
    xr = (xx - x0) * np.cos(th) + (yy - y0) * np.sin(th)   # along the carrier (across the bars)
    yr = -(xx - x0) * np.sin(th) + (yy - y0) * np.cos(th)  # along the bars
    return amp * np.exp(-(xr ** 2 / (2 * sa ** 2) + yr ** 2 / (2 * sb ** 2))) * np.cos(2 * np.pi * f * xr + ph) + off


def fit_gabor(mei, mask):
    """Least-squares Gabor fit to the unmasked MEI: starts over 6 orientations x 3 spatial frequencies x 2 phases
    (centre and size from the mask); spatial frequency bounded to 0.5-8 cycles / deg so that the fit keeps a carrier."""
    h, w = mei.shape
    wgt = np.abs(mei - mei.mean()) * mask
    yy, xx = np.mgrid[:h, :w]
    x0, y0 = float((wgt * xx).sum() / wgt.sum()), float((wgt * yy).sum() / wgt.sum())
    s0 = np.sqrt(mask.sum() / np.pi) / 2
    amp0 = float(np.abs(mei - mei.mean()).max())
    lo = [0, 0, 1.0, 1.0, -np.inf, 0.5 * M3.DPP, -np.inf, 0, -np.inf]
    hi = [w - 1, h - 1, w, h, np.inf, 8.0 * M3.DPP, np.inf, np.inf, np.inf]
    best = None
    for th0 in np.arange(6) * np.pi / 6:
        for f0 in np.array([0.75, 1.5, 3.0]) * M3.DPP:
            for ph0 in (0.0, np.pi / 2):
                p0 = [x0, y0, s0, s0, th0, f0, ph0, amp0, float(mei.mean())]
                res = least_squares(lambda p: (gabor_image(p, mei.shape) - mei).ravel(), p0, bounds=(lo, hi), max_nfev=300)
                if best is None or res.cost < best.cost:
                    best = res
    return best.x


def gabor_filter(p, shape, balance):
    """The fitted Gabor as a filter, peak 1. balance='envelope': the carrier is made zero-mean under its envelope, so
    the filter does not respond to uniform luminance anywhere; 'canvas': the Letter's Model A recipe, the mean over the
    image subtracted (leaves a uniform offset outside the envelope when the Gabor has few cycles)."""
    x0, y0, sa, sb, th, f, ph = p[:7]
    if balance == "canvas":
        g = gabor_image(list(p[:7]) + [1.0, 0.0], shape)
        g = g - g.mean()
    else:
        yy, xx = np.mgrid[:shape[0], :shape[1]].astype(float)
        xr = (xx - x0) * np.cos(th) + (yy - y0) * np.sin(th)
        yr = -(xx - x0) * np.sin(th) + (yy - y0) * np.cos(th)
        env = np.exp(-(xr ** 2 / (2 * sa ** 2) + yr ** 2 / (2 * sb ** 2)))
        car = np.cos(2 * np.pi * f * xr + ph)
        g = env * (car - (env * car).sum() / env.sum())
    return g / np.abs(g).max()


class GaborNeuron(nn.Module):
    """(B, 1, H, W) -> (B, 1): ELU(<filter, image>) + 1, Coen-Cagli et al.'s Model A with an arbitrary Gabor."""

    def __init__(self, filt):
        super().__init__()
        self.register_buffer("f", torch.tensor(filt, dtype=torch.float32)[None, None])

    def forward(self, x):
        return (F.elu((x * self.f).sum(dim=(1, 2, 3))) + 1)[:, None]


def off_share(surround, theta):
    Fs, ang = orient_energy(surround)
    d = np.abs(((ang - theta) + np.pi / 2) % np.pi - np.pi / 2)
    return float(Fs[d > np.pi / 4].sum() / Fs.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neurons", nargs="+", default=K_MACAQUE)
    ap.add_argument("--twin", action="store_true", help="also score the Gabor neuron's surround on the macaque model")
    ap.add_argument("--balance", choices=("envelope", "canvas"), default="envelope", help="see gabor_filter")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--centre", choices=("mei", "gabor"), default="mei",
                    help="centre of the optimization: the neuron's masked MEI (default), or the fitted Gabor inside the "
                         "same mask, scaled to the masked MEI's L2 norm (panel j shows Model A, the "
                         "Gabor, with its own surround)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from fu2026_letter_reply.macaque import compat  # noqa: F401  (featurevis, before surround_opt)
    from fu2026_letter_reply.macaque.surround_opt import optimize_surrounds
    D = M3.load()
    num, arrays = {}, {}
    for u in args.neurons:
        a = np.load(M3.ds_path("records", f"{u}.npz"))
        rec = json.loads(M3.ds_path("records", f"{u}.json").read_text())
        mei, mask, fac = a["mei"].astype(float), a["mask"].astype(float), a["facilitatory"].astype(float)
        p = fit_gabor(mei, mask)
        g = gabor_image(p, mei.shape) - p[8]
        centre = mei * mask
        if args.centre == "gabor":
            centre = g * mask * np.linalg.norm(centre) / np.linalg.norm(g * mask)
        filt = gabor_filter(p, mei.shape, args.balance)
        r_all = float(np.corrcoef(g.ravel(), (mei - mei.mean()).ravel())[0, 1])
        inm = mask > 0.5
        r_in = float(np.corrcoef(g[inm], mei[inm])[0, 1])
        model = GaborNeuron(filt).to(args.device).eval()
        comp, resp = optimize_surrounds(model, [0], centre[None], mask[None], objective="max", device=args.device)
        comp = comp[0].astype(float)
        d_c = float((filt * centre).sum())
        d_gab = float((filt * (comp - centre)).sum())
        d_mod = float((filt * (fac - centre)).sum())
        Fm, angm = orient_energy(centre)
        th = 0.5 * np.angle(np.sum(Fm * np.exp(2j * angm)))  # the MEI's dominant bar orientation
        out = (1 - mask)
        s_gab, s_mod = (comp - centre) * out, (fac - centre) * out
        num[u] = dict(
            index=rec["index"], gabor=dict(x0=p[0], y0=p[1], sd_carrier_px=p[2], sd_bars_px=p[3],
                                           carrier_deg=float(np.degrees(p[4]) % 180), sf_cpd=float(p[5] / M3.DPP), phase=p[6]),
            fit_r=r_all, fit_r_in_mask=r_in, centre_drive=d_c,
            gabor_drive_fac_own_pct=100 * d_gab / d_c, gabor_drive_fac_model_surround_pct=100 * d_mod / d_c,
            gabor_response_fac_own_pct=float(100 * (resp[0] - (np.exp(d_c) if d_c < 0 else d_c + 1)) / (np.exp(d_c) if d_c < 0 else d_c + 1)),
            off_share_gabor_surround=off_share(s_gab, th), off_share_model_surround=off_share(s_mod, th),
            surround_pattern_r=float(np.corrcoef(s_gab[out > 0.5], s_mod[out > 0.5])[0, 1]),
            model_fac_whole_pct=D[u]["fac_whole"], srf_low=D[u]["lo"], srf_high=D[u]["hi"])
        arrays.update({f"{u}/centre": centre, f"{u}/mei": mei, f"{u}/mask": mask, f"{u}/facilitatory": fac, f"{u}/gabor": g,
                       f"{u}/gabor_facilitatory": comp})
        e = num[u]
        print(f"{u}: fit r {e['fit_r']:.2f} (in mask {e['fit_r_in_mask']:.2f}), SF {e['gabor']['sf_cpd']:.2f} cpd | Gabor neuron: own surround "
              f"+{e['gabor_drive_fac_own_pct']:.0f}% drive, model's surround {e['gabor_drive_fac_model_surround_pct']:+.0f}% | off-orientation share: "
              f"Gabor surround {e['off_share_gabor_surround']:.2f}, model surround {e['off_share_model_surround']:.2f} | pattern r "
              f"{e['surround_pattern_r']:+.2f} | model neuron, own surround {e['model_fac_whole_pct']:+.1f}%", flush=True)
    if args.twin:  # the model neuron's response to the Gabor neuron's surround
        from fu2026_letter_reply.macaque.twin import MacaqueTwin
        twin = MacaqueTwin(device=args.device)
        for u in args.neurons:
            idx = num[u]["index"]
            x = np.stack([arrays[f"{u}/mei"] * arrays[f"{u}/mask"], arrays[f"{u}/facilitatory"], arrays[f"{u}/gabor_facilitatory"],
                          arrays[f"{u}/centre"]])
            R = np.asarray(twin.respond(x, [idx]))[:, 0]
            num[u]["model_response_fac_own_pct"] = float(100 * (R[1] - R[0]) / R[0])
            # the Gabor neuron's composite relative to its own centre (the MEI unless --centre gabor)
            num[u]["model_response_fac_gabor_surround_pct"] = float(100 * (R[2] - R[3]) / R[3])
            print(f"{u}: model neuron, own surround {num[u]['model_response_fac_own_pct']:+.1f}%, Gabor neuron's surround "
                  f"{num[u]['model_response_fac_gabor_surround_pct']:+.1f}%", flush=True)
    num["_settings"] = dict(balance=args.balance, neurons=args.neurons, centre=args.centre)
    results("macaque", f"k_gabor_comparison{args.tag}.json").write_text(json.dumps(num, indent=1, default=float))
    np.savez_compressed(results("macaque", f"k_gabor_comparison{args.tag}.npz"), **arrays)


if __name__ == "__main__":
    main()
