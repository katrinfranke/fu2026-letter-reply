"""Response and prediction metrics on the repeated test images."""

import numpy as np


def corr(y1, y2, axis=0, eps=1e-8):
    """staticnet_experiments.utils.corr: ddof=1 z-scores, then mean of the product."""
    y1 = (y1 - y1.mean(axis=axis, keepdims=True)) / (y1.std(axis=axis, keepdims=True, ddof=1) + eps)
    y2 = (y2 - y2.mean(axis=axis, keepdims=True)) / (y2.std(axis=axis, keepdims=True, ddof=1) + eps)
    return (y1 * y2).mean(axis=axis)


def oracle_metrics(y, yhat, hashes):
    """Per-neuron test metrics from repeated images (trials x neurons arrays).

    single_trial_corr: prediction vs single trials. corr_to_average: prediction vs the repeat average
    (Fu et al.'s "test correlation" for neuron selection). ccnorm: Schoppe et al. (2016), with the signal
    power estimated from unequal repeat counts as var(repeat mean) - mean over images of
    (trial variance / n repeats). cc_max: the ceiling that ccnorm divides by.
    """
    single = corr(y, yhat, axis=0)
    uniq, inv = np.unique(hashes, return_inverse=True)
    n_img, n_neu = len(uniq), y.shape[1]
    ybar, pbar, noise = np.zeros((n_img, n_neu)), np.zeros((n_img, n_neu)), np.zeros((n_img, n_neu))
    for i in range(n_img):
        sel = inv == i
        ybar[i] = y[sel].mean(0)
        pbar[i] = yhat[sel].mean(0)
        noise[i] = y[sel].var(0, ddof=1) / sel.sum() if sel.sum() > 1 else 0.0
    avg = corr(ybar, pbar, axis=0)
    var_mean = ybar.var(0, ddof=1)
    signal_power = var_mean - noise.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cc_max = np.sqrt(np.clip(signal_power, 0, None) / var_mean)
        ccnorm = np.where(cc_max > 0, avg / cc_max, np.nan)
    return dict(single_trial_corr=single, corr_to_average=avg, cc_max=cc_max, ccnorm=ccnorm)


def loo_reliability(r, hashes):
    """Fu et al.'s response reliability (STAR Methods, "Selection of neurons for closed-loop").

    Per neuron, the correlation across repeated test trials between the single-trial response and the
    leave-one-out mean of the other repeats of the same image. r: trials x neurons.
    """
    uniq, inv, counts = np.unique(hashes, return_inverse=True, return_counts=True)
    keep = counts[inv] >= 2
    r, inv = r[keep], inv[keep]
    sums = np.zeros((len(uniq), r.shape[1]))
    np.add.at(sums, inv, r)
    loo = (sums[inv] - r) / (counts[inv] - 1)[:, None]
    rz = (r - r.mean(0)) / (r.std(0) + 1e-12)
    lz = (loo - loo.mean(0)) / (loo.std(0) + 1e-12)
    return (rz * lz).mean(0)
