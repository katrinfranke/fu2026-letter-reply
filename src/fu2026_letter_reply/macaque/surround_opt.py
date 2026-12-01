"""Surround optimization as in lucabaroni/center-surround ``create_surround``, batched over neurons,
with an optional region the surround may not use.

``create_surround`` runs featurevis.gradient_ascent on one image with Jiakun's ``ChangeSurroundStd``
as transform: the composite is MEI*mask plus the optimization variable x on the surround, rescaled so
that x's std weighted by the surround mask (statsmodels DescrStatsW, ddof 0, not differentiated)
equals ``surround_std``. This runs the same loop for a batch of neurons: plain SGD, the gradient
blurred with featurevis GaussianBlur (negated to minimize), then ChangeStd(surround_std) and
ClipRange after each step, from the same seeded start for every neuron.

``allowed`` (default 1 - mask) is where the surround may put contrast; ``(1 - mask) * (1 - disk)``
keeps a disk around the RF gray. The rescaling then measures the surround's std over that region (``norm="allowed"``),
or, with ``norm="full"``, Fu et al.'s full-field norm: the std of the restricted surround
(x * allowed) weighted by 1 - mask, so the surround keeps the original total contrast, concentrated in ``allowed``.
Import ``fu2026_letter_reply.macaque.compat`` first (featurevis).
"""
import numpy as np
import torch
import featurevis.ops as ops

PIXEL_MIN, PIXEL_MAX = -1.7876, 2.1919


def optimize_surrounds(model, idxs, meis, masks, allowed=None, objective="max", surround_std=0.10,
                       blur=3.0, step_size=10, num_iterations=1000, seed=42, device="cuda", norm="allowed"):
    """Composites (B, 93, 93) and responses (B,) for neurons ``idxs``; meis, masks, allowed: (B, 93, 93)."""
    as_t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)[:, None]  # noqa: E731
    meis, masks = as_t(meis), as_t(masks)
    allowed = 1 - masks if allowed is None else as_t(allowed)
    center = meis * masks
    idxs = torch.as_tensor(np.asarray(idxs), device=device)
    rows = torch.arange(len(idxs), device=device)
    w_sum = allowed.sum(dim=(1, 2, 3), keepdim=True)
    assert norm in ("allowed", "full")
    w_full = 1 - masks
    w_full_sum = w_full.sum(dim=(1, 2, 3), keepdim=True)

    def transform(x):
        with torch.no_grad():
            if norm == "full":  # std of the restricted surround over the whole surround area (Fu et al.'s weights)
                a = x * allowed
                mean = (w_full * a).sum(dim=(1, 2, 3), keepdim=True) / w_full_sum
                sur_std = torch.sqrt((w_full * (a - mean) ** 2).sum(dim=(1, 2, 3), keepdim=True) / w_full_sum)
            else:
                mean = (allowed * x).sum(dim=(1, 2, 3), keepdim=True) / w_sum
                sur_std = torch.sqrt((allowed * (x - mean) ** 2).sum(dim=(1, 2, 3), keepdim=True) / w_sum)
        return center + x * allowed * surround_std / sur_std

    torch.manual_seed(seed)
    x = (torch.randn(1, 1, 93, 93, device=device) * 0.5).repeat(len(idxs), 1, 1, 1).requires_grad_()
    opt = torch.optim.SGD([x], lr=step_size)
    blur_op = ops.GaussianBlur(blur)
    sign = 1.0 if objective == "max" else -1.0
    for _ in range(num_iterations):
        opt.zero_grad()
        (-model(transform(x))[rows, idxs].sum()).backward()
        x.grad = sign * blur_op(x.grad)
        opt.step()
        with torch.no_grad():
            std = torch.std(x.view(len(x), -1), dim=-1).view(-1, 1, 1, 1)
            x[:] = torch.clamp(x * (surround_std / (std + 1e-9)), PIXEL_MIN, PIXEL_MAX)
    with torch.no_grad():
        full = transform(x)
        resp = model(full)[rows, idxs]
    return full[:, 0].cpu().numpy(), resp.cpu().numpy()
