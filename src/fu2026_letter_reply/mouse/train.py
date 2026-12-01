"""Training and evaluation, following staticnet's TrainConfig.Default.train (cajal/inception_loop2019).

Objective per batch: mean Poisson loss over trials and neurons (attorch ``PoissonLoss``) plus the core,
readout, shifter and modulator regularisers. Adam at each learning rate of the schedule (0.005, then 0.001),
a fresh optimiser per stage, each stage run with early stopping on the mean validation correlation
(patience 10, tolerance 1e-6, restore best) up to 500 epochs in total. Batch size 125. The early-stopping
generator and the batch cycler are neuralpredictors'.
"""

import time
from functools import partial

import numpy as np
import torch
from neuralpredictors.training import LongCycler, early_stopping

from fu2026_letter_reply.common.metrics import corr, oracle_metrics


def poisson_loss(output, target, eps=1e-12):
    return (output - target * torch.log(output + eps)).mean()


@torch.no_grad()
def predict(model, loader, data_key, device):
    ys, yhats = [], []
    for b in loader:
        yhat = model(b.images.to(device), data_key=data_key, behavior=b.behavior.to(device),
                     pupil_center=b.pupil_center.to(device))
        ys.append(b.responses.cpu().numpy())
        yhats.append(yhat.cpu().numpy())
    return np.vstack(ys), np.vstack(yhats)


def correlation_closure(model, loaders, device):
    was_training = model.training
    model.eval()
    co = np.hstack([corr(*predict(model, loader, k, device), axis=0) for k, loader in loaders.items()])
    model.train(was_training)
    return co.mean()


def train(model, loaders, seed, schedule=(0.005, 0.001), max_epoch=500, patience=10, tolerance=1e-6,
          device="cuda", log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device)
    model.train()
    stop = partial(correlation_closure, loaders=loaders["validation"], device=device)

    def objective(data_key, b):
        out = model(b.images.to(device), data_key=data_key, behavior=b.behavior.to(device),
                    pupil_center=b.pupil_center.to(device))
        return poisson_loss(out, b.responses.to(device)) + model.regularizer(data_key)

    epoch, history, t0 = 0, [], time.time()
    for lr in schedule:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for epoch, val in early_stopping(model, stop, interval=1, patience=patience, start=epoch,
                                         max_iter=max_epoch, maximize=True, tolerance=tolerance,
                                         restore_best=True):
            history.append(dict(epoch=epoch, lr=lr, val_corr=float(val), t=time.time() - t0))
            log(f"epoch {epoch:3d}  lr {lr:g}  val corr {val:.4f}  ({time.time() - t0:.0f} s)")
            for data_key, b in LongCycler(loaders["train"]):
                optimizer.zero_grad()
                objective(data_key, b).backward()
                optimizer.step()
    model.eval()
    return model, history


def evaluate(model, loaders, dat, device="cuda", test_groups=None):
    """Validation correlation and test oracle metrics per neuron.

    ``test_groups``: optional {name: boolean mask over test trials}, e.g. full-field vs aperture images;
    the oracle metrics are then also computed within each group.
    """
    (k, loader), = loaders["validation"].items()
    out = {"validation": dict(single_trial_corr=corr(*predict(model, loader, k, device), axis=0))}
    (k, loader), = loaders["test"].items()
    y, yhat = predict(model, loader, k, device)
    hashes = dat.condition_hashes[np.where(dat.tiers == "test")[0]]
    out["test"] = oracle_metrics(y, yhat, hashes)
    for name, sel in (test_groups or {}).items():
        out[f"test[{name}]"] = oracle_metrics(y[sel], yhat[sel], hashes[sel])
    return out
