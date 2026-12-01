"""Candidate sheet for panel k: macaque MEI + facilitatory surrounds (Fu et al.'s Fig. 4 model,
shipped twin) whose surround holds orientations other than the MEI's, in particular orthogonal ones.

Per neuron: the MEI's dominant orientation from the power spectrum of the masked MEI; the surround term
(facilitatory - MEI * mask) * (1 - mask) windowed to the composite's region, its power spectrum (DC and the lowest
ring removed); off-orientation share = energy more than 45 deg from the MEI's orientation / all energy (0.5 = flat).
Neurons with a facilitating surround (shipped twin), sorted by that share.

    python analysis/6_macaque/k_ortho_candidates.py

Writes results/macaque/k_ortho_candidates.json (the original's candidate sheet, candidates_k_macaque.png, is cut).
"""
import argparse
import json

import numpy as np

from fu2026_letter_reply.macaque import sets as M3  # noqa: E402
from fu2026_letter_reply.paths import results  # noqa: E402


def orient_energy(img):
    """Power per orientation (angle of the grating's bars, rad in [0, pi)) of img, DC and lowest ring removed."""
    F = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2
    h, w = img.shape
    ky, kx = np.meshgrid(np.arange(h) - h // 2, np.arange(w) - w // 2, indexing="ij")
    r = np.hypot(kx / w, ky / h)
    ang = (np.arctan2(ky / h, kx / w) + np.pi / 2) % np.pi  # bar orientation = frequency direction + 90 deg
    keep = r > 1.5 / max(h, w)
    return F[keep], ang[keep]


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    D = M3.load()
    rows = []
    for u, p in D.items():
        a = np.load(M3.ds_path("records", f"{u}.npz"))
        mask = a["mask"]
        F, ang = orient_energy(a["mei"] * mask)
        th = 0.5 * np.angle(np.sum(F * np.exp(2j * ang)))  # dominant bar orientation (circular mean of doubled angles)
        sur = (a["facilitatory"] - a["mei"] * mask) * (1 - mask)
        Fs, angs = orient_energy(sur)
        d = np.abs(((angs - th) + np.pi / 2) % np.pi - np.pi / 2)
        off = float(Fs[d > np.pi / 4].sum() / Fs.sum())
        ortho = float(Fs[d > np.pi / 3].sum() / Fs.sum())
        rows.append(dict(u=u, off_share=off, ortho_share=ortho, mei_ori_deg=float(np.degrees(th) % 180),
                         fac_whole=p.get("fac_whole"), si=p.get("si"), lo=p.get("lo"), hi=p.get("hi"), mei=p.get("mei")))
    rows = [r for r in rows if r["fac_whole"] is not None and r["fac_whole"] > 0]
    rows.sort(key=lambda r: -r["off_share"])
    results("macaque", "k_ortho_candidates.json").write_text(json.dumps(rows, indent=1, default=float))
    print(len(rows), "facilitating neurons; off-orientation share median", np.median([r["off_share"] for r in rows]))


if __name__ == "__main__":
    main()
