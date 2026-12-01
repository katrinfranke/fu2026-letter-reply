"""Orientation content of an image from its 2-D Fourier spectrum, for any image size (square pixels).

Orientation is the angle of a Fourier component (mod 180 deg), measured relative to a reference (the MEI's
dominant orientation). The DC component has no orientation and is left out of the shares.
"""
from functools import lru_cache

import numpy as np

ISO_HALF_WIDTH = 22.5


@lru_cache(maxsize=8)
def _angles(h, w):
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    return np.mod(np.degrees(np.arctan2(fy, fx)), 180), (fx == 0) & (fy == 0)


def power(img):
    _, dc = _angles(*img.shape)
    p = np.abs(np.fft.fft2(img)) ** 2
    p[dc] = 0
    return p


def dominant_angle(img):
    """Power-weighted circular mean of the component angles (deg, mod 180)."""
    angle, _ = _angles(*img.shape)
    z = (power(img) * np.exp(2j * np.radians(angle))).sum()
    return float(np.mod(np.degrees(np.angle(z)) / 2, 180))


def rel_angle(theta, shape):
    """|component angle - theta| folded to [0, 90] deg."""
    angle, _ = _angles(*shape)
    return np.abs(np.mod(angle - theta + 90, 180) - 90)


def shares(img, theta):
    """Share of spectral power iso (<= 22.5 deg from theta), oblique, orthogonal (> 67.5 deg); a flat
    spectrum gives 0.25 / 0.5 / 0.25."""
    p, d = power(img), rel_angle(theta, img.shape)
    t = p.sum()
    return dict(iso=float(p[d <= ISO_HALF_WIDTH].sum() / t),
                oblique=float(p[(d > ISO_HALF_WIDTH) & (d <= 90 - ISO_HALF_WIDTH)].sum() / t),
                orthogonal=float(p[d > 90 - ISO_HALF_WIDTH].sum() / t))


def split(s, theta, region):
    """Iso-oriented part of s and the rest (DC included), both multiplied by ``region``; they add up to s
    wherever s is already confined to the region."""
    _, dc = _angles(*s.shape)
    w = (rel_angle(theta, s.shape) <= ISO_HALF_WIDTH) & ~dc
    iso = np.real(np.fft.ifft2(np.fft.fft2(s) * w)) * region
    return iso, s - iso


def gabor_energy(images, geometry, theta0, sf_cpd, n_ori=8, cycles_per_sd=0.6, device="cpu"):
    """Oriented energy |image * g_k|^2 as a torch tensor (B, n_ori, H, W): quadrature Gabor pairs at sf_cpd, envelope
    SD cycles_per_sd / sf_cpd, orientations theta0 + k pi / n_ori (rad, the grating convention of common.stimuli, so
    channel 0 is theta0); zero-padded FFT convolution. ``images``: (B, H, W) array or tensor."""
    import torch
    H, W = geometry.height, geometry.width
    Hp, Wp = 2 * H, 2 * W
    yy, xx = torch.meshgrid(torch.arange(Hp, device=device) - Hp // 2, torch.arange(Wp, device=device) - Wp // 2, indexing="ij")
    xd, yd = xx * geometry.deg_per_px, -yy * geometry.deg_per_px                 # degrees, y up
    sd = cycles_per_sd / sf_cpd
    kern = [torch.exp(-(xd ** 2 + yd ** 2) / (2 * sd ** 2)) * torch.exp(1j * 2 * np.pi * sf_cpd * (np.cos(o) * yd - np.sin(o) * xd))
            for o in theta0 + np.arange(n_ori) * np.pi / n_ori]
    K = torch.fft.fft2(torch.fft.ifftshift(torch.stack(kern), dim=(-2, -1)))
    x = torch.as_tensor(images, dtype=torch.float32, device=device)
    pad = torch.zeros((len(x), Hp, Wp), device=device)
    pad[:, :H, :W] = x
    F = torch.fft.fft2(pad)
    return torch.stack([torch.fft.ifft2(F * K[k]).abs()[:, :H, :W] ** 2 for k in range(n_ori)], 1)
