"""Fu et al.'s MEI and surround optimisation for many neurons at once, with the same results.

``mouse_twin.mei.neuron_images`` runs Fu et al.'s ``analysis/base.py`` one neuron at a time: about 14 min per
neuron with a 5-model ensemble on the shared GPU. Here all selected neurons are optimised in one batch, each
image for its own neuron, with featurevis' own ``gradient_ascent``, ``ChangeStd``, ``GaussianBlur`` and
``MultiplyBy``. This is exact because:

- the model is in eval mode (BatchNorm uses running statistics), so images in a batch do not interact;
- the objective is the sum over images of each image's own neuron, so each image gets its neuron's gradient;
- SGD without momentum, ``ChangeStd`` and ``GaussianBlur`` act per image;
- only the selected neurons are read out: a neuron's response depends only on the shared core, shifter and
  modulator MLP plus its own readout location, features, bias and modulator output weights;
- every image starts from the noise image Fu et al.'s functions draw after ``torch.manual_seed(mei_seed)``.

The one featurevis operation that is not per image is ``ChangeSurroundStd`` (it takes one MEI and mask and
computes the surround std over the whole input), so ``BatchedChangeSurroundStd`` repeats its arithmetic per
image. ``tests/test_mei_batched.py`` checks the batched results against Fu et al.'s per-neuron functions.
"""

import copy

import numpy as np
import torch
from statsmodels.stats import weightstats as wt

from fu2026_letter_reply.mouse import GEOMETRY
from fu2026_letter_reply.mouse.mei import MEI_PARAMS, SURROUND_PARAMS, fu_modules


def subset_model(model, data_key, neuron_idx):
    """Copy of ``model`` whose readout and modulator output only the neurons in ``neuron_idx`` (in order)."""
    m = copy.deepcopy(model).eval()
    idx = torch.as_tensor(np.asarray(neuron_idx), dtype=torch.long)
    ro = m.readout[data_key]
    with torch.no_grad():
        ro.grid = torch.nn.Parameter(ro.grid.data[:, idx].clone())
        ro.features = torch.nn.Parameter(ro.features.data[..., idx].clone())
        ro.bias = torch.nn.Parameter(ro.bias.data[idx].clone())
        ro.outdims = len(idx)
        lin = m.modulator[data_key].linear
        new = torch.nn.Linear(lin.in_features, len(idx)).to(lin.weight.device)
        new.weight.data, new.bias.data = lin.weight.data[idx].clone(), lin.bias.data[idx].clone()
        m.modulator[data_key].linear = new
    return m


class BatchedObjective:
    """f(x) = sum_b mean_over_models response_of_neuron_b(x_b); x is (B, 1, H, W), one image per neuron."""

    def __init__(self, models, data_key, neuron_idx, eye_pos, behavior):
        self.models = [subset_model(m, data_key, neuron_idx) for m in models]
        self.key, self.n = data_key, len(neuron_idx)
        self.eye, self.beh = eye_pos, behavior

    def responses(self, x):
        b = x.shape[0]
        eye, beh = self.eye.expand(b, -1), self.beh.expand(b, -1)
        r = torch.stack([m.fu_call(x, self.key, eye_pos=eye, behavior=beh) for m in self.models]).mean(0)
        return r[torch.arange(b), torch.arange(b)]  # image b -> neuron b

    def __call__(self, x):
        return self.responses(x).sum()


class BatchedChangeSurroundStd:
    """featurevis.ops.ChangeSurroundStd applied to each image with its own MEI and mask.

    ``allowed`` (default 1 - mask) is where the surround may put contrast. ``norm`` (restricted surrounds only):
    "allowed" measures the surround's std over that region, as in the macaque ``surround_opt.optimize_surrounds``
    (the earlier restricted-surround control: Fu's per-pixel contrast there); "full" keeps Fu et al.'s full-field
    norm, the std of the (restricted) surround measured with Fu's weights 1 - mask, so the surround keeps Fu's total
    contrast (SD 0.1 over the whole surround area) concentrated in ``allowed``.
    """

    def __init__(self, meis, masks, std, allowed=None, norm="allowed"):
        self.mei = torch.tensor(np.stack(meis), dtype=torch.float32, device="cuda")[:, None]
        self.mask = torch.tensor(np.stack(masks), dtype=torch.float32, device="cuda")[:, None]
        self.sur_mask = 1 - self.mask if allowed is None else \
            torch.tensor(np.stack(allowed), dtype=torch.float32, device="cuda")[:, None]
        assert norm in ("allowed", "full")
        self.full_norm = norm == "full" and allowed is not None
        self.center_std = torch.tensor([np.std(m * k) for m, k in zip(meis, masks)], dtype=torch.float32,
                                       device="cuda").view(-1, 1, 1, 1)
        self.std = np.array([float(std[0]), float(std[1])])

    def __call__(self, x, iteration=None):
        if self.full_norm:  # std of the restricted surround over Fu's full surround area, on the GPU for all images at once
            with torch.no_grad():  # (the same weighted std as statsmodels' DescrStatsW, ddof 0)
                a = x.detach() * self.sur_mask
                w = 1 - self.mask
                m = (a * w).sum(dim=(1, 2, 3), keepdim=True) / w.sum(dim=(1, 2, 3), keepdim=True)
                sur_std = torch.sqrt((((a - m) ** 2) * w).sum(dim=(1, 2, 3), keepdim=True) / w.sum(dim=(1, 2, 3), keepdim=True))
                c_std = self.center_std if self.std[0] == 0 else torch.full_like(self.center_std, self.std[0])
                s_std = sur_std if self.std[1] == 0 else torch.full_like(sur_std, self.std[1])
            return self.mei * self.mask * c_std / self.center_std + x * self.sur_mask * s_std / sur_std
        with torch.no_grad():
            xs, sm = x.detach().cpu().numpy()[:, 0], self.sur_mask.cpu().numpy()[:, 0]
            sur_std = np.array([wt.DescrStatsW(a.flatten(), w.flatten()).std for a, w in zip(xs, sm)])
            c_std = self.center_std if self.std[0] == 0 else torch.full_like(self.center_std, self.std[0])
            s_std = sur_std if self.std[1] == 0 else np.full(len(xs), self.std[1])
            sur_std = torch.tensor(sur_std, dtype=torch.float32, device="cuda").view(-1, 1, 1, 1)
            s_std = torch.tensor(s_std, dtype=torch.float32, device="cuda").view(-1, 1, 1, 1)
        return self.mei * self.mask * c_std / self.center_std + x * self.sur_mask * s_std / sur_std


def _initial(n, mei_params, scale):
    torch.manual_seed(mei_params["mei_seed"])
    shape = (mei_params["num_initializations"], 1, mei_params["height"], mei_params["width"])
    one = torch.randn(shape, device="cuda")  # what Fu et al.'s per-neuron functions draw
    return (one * scale).repeat(n, 1, 1, 1)


def batched_images(models, data_key, neuron_idx, eye_pos, behavior, mei_params=MEI_PARAMS,
                   sur_params=SURROUND_PARAMS, steps=("mei", "facilitatory", "suppressive", "contrast_matched"),
                   objective=None):
    """Fu et al.'s per-neuron sequence (mei.neuron_images) for all neurons at once.

    Returns a list with one dict per neuron, with the same keys as ``mei.neuron_images``. ``objective``: any object
    with ``responses(x)`` (image b -> neuron b) and ``__call__`` = their sum, used instead of the CNN ensemble (e.g.
    the simulated neurons themselves; scripts/mouse/null_gt_surrounds.py)."""
    base, fv = fu_modules()
    f = objective if objective is not None else BatchedObjective(models, data_key, neuron_idx, eye_pos, behavior)
    n, lr, iters = len(neuron_idx), mei_params["step_size"], mei_params["num_iterations"]
    blur = fv.ops.GaussianBlur(float(mei_params["blur_sigma"]))

    def per_image_act(x):
        with torch.no_grad():
            return f.responses(x).cpu().numpy()

    out = [dict() for _ in range(n)]
    c = float(mei_params["contrast"])
    meis, _, _ = fv.gradient_ascent(f, _initial(n, mei_params, c), post_update=fv.ops.ChangeStd(c),
                                    gradient_f=blur, step_size=lr, num_iterations=iters)
    meis_np = meis.cpu().numpy()[:, 0]
    a_mei = per_image_act(meis)
    for i in range(n):
        mask, mx, my, mmean, mstd = base.compute_mei_mask(meis_np[i], base.mask_parameters)
        out[i].update(mei=meis_np[i], mei_mask=mask, mask_x=mx, mask_y=my, mei_mean_in_mask=mmean,
                      mei_std_in_mask=mstd, act_mei_optimised=float(a_mei[i]),
                      masked_mei=meis_np[i] * mask, mei_equal_area_deg=GEOMETRY.equal_area_diameter(mask))
    out_masked = per_image_act(torch.tensor(np.stack([o["masked_mei"] for o in out]), device="cuda")[:, None])
    for i in range(n):
        out[i]["act_masked_mei"] = float(out_masked[i])

    sur_std = [float(sur_params["center_std"]), float(sur_params["surround_std"])]
    transform = BatchedChangeSurroundStd([o["mei"] for o in out], [o["mei_mask"] for o in out], sur_std)
    for name, sign in (("facilitatory", 1), ("suppressive", -1)):
        if name not in steps:
            continue
        grad_f = fv.utils.Compose([blur] if sign > 0 else [blur, fv.ops.MultiplyBy(-1)])
        x, _, _ = fv.gradient_ascent(f, _initial(n, mei_params, c), post_update=fv.ops.ChangeStd(sur_std[1]),
                                     gradient_f=grad_f, transform=transform, step_size=lr, num_iterations=iters)
        full = transform(x)
        full_np, acts = full.detach().cpu().numpy()[:, 0], per_image_act(full)
        for i in range(n):
            smask = base.generate_surround_mask(full_np[i], base.surround_mask_params)[0]
            out[i].update({name: full_np[i], f"{name}_mask": smask, f"act_{name}": float(acts[i]),
                           f"{name}_equal_area_deg": GEOMETRY.equal_area_diameter(smask)})

    if "contrast_matched" in steps and "facilitatory" in steps:
        x_np, acts = _contrast_matched(f, [o["facilitatory"] for o in out], mei_params, fv)
        for i in range(n):
            out[i].update(contrast_matched_mei=x_np[i], act_contrast_matched_mei=float(acts[i]))
    return out


def _contrast_matched(f, facilitatory, mei_params, fv):
    """Fu et al.'s NormMEI: an MEI re-optimised at the full-field SD of the neuron's facilitatory composite."""
    n = len(facilitatory)
    target = torch.tensor([np.std(c) for c in facilitatory], dtype=torch.float32, device="cuda")
    torch.manual_seed(mei_params["mei_seed"])
    one = torch.randn((mei_params["num_initializations"], 1, mei_params["height"], mei_params["width"]),
                      device="cuda")
    init = one.repeat(n, 1, 1, 1) * target.view(-1, 1, 1, 1)
    x, _, _ = fv.gradient_ascent(f, init, post_update=fv.ops.ChangeStd(target),
                                 gradient_f=fv.ops.GaussianBlur(float(mei_params["blur_sigma"])),
                                 step_size=mei_params["step_size"], num_iterations=mei_params["num_iterations"])
    with torch.no_grad():
        acts = f.responses(x).cpu().numpy()
    return x.detach().cpu().numpy()[:, 0], acts


def contrast_matched_meis(models, data_key, neuron_idx, eye_pos, behavior, facilitatory, mei_params=MEI_PARAMS):
    """``batched_images``' contrast-matched step on its own, from given facilitatory composites."""
    _, fv = fu_modules()
    f = BatchedObjective(models, data_key, neuron_idx, eye_pos, behavior)
    return _contrast_matched(f, facilitatory, mei_params, fv)


def optimize_surrounds(models, data_key, neuron_idx, meis, masks, eye_pos, behavior, allowed=None, objective="max",
                       mei_params=MEI_PARAMS, sur_params=SURROUND_PARAMS, norm="allowed"):
    """Fu et al.'s facilitatory ("max") or suppressive ("min") surround for given MEIs and masks, batched;
    optionally restricted to ``allowed``. Returns composites (B, H, W) and responses (B,)."""
    _, fv = fu_modules()
    f = BatchedObjective(models, data_key, neuron_idx, eye_pos, behavior)
    n = len(neuron_idx)
    sur_std = [float(sur_params["center_std"]), float(sur_params["surround_std"])]
    transform = BatchedChangeSurroundStd(meis, masks, sur_std, allowed=allowed, norm=norm)
    blur = fv.ops.GaussianBlur(float(mei_params["blur_sigma"]))
    grad_f = fv.utils.Compose([blur] if objective == "max" else [blur, fv.ops.MultiplyBy(-1)])
    x, _, _ = fv.gradient_ascent(f, _initial(n, mei_params, float(mei_params["contrast"])),
                                 post_update=fv.ops.ChangeStd(sur_std[1]), gradient_f=grad_f, transform=transform,
                                 step_size=mei_params["step_size"], num_iterations=mei_params["num_iterations"])
    full = transform(x)
    with torch.no_grad():
        resp = f.responses(full).cpu().numpy()
    return full.detach().cpu().numpy()[:, 0], resp


__all__ = ["optimize_surrounds", "batched_images", "contrast_matched_meis", "subset_model", "BatchedObjective",
           "BatchedChangeSurroundStd"]
