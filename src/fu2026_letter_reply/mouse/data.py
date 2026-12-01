"""Loaders for the Fu et al. (2026) Zenodo scans (10.5281/zenodo.18156776).

The files are neuro_data-style static h5 sets, which neuralpredictors' ``StaticImageSet`` reads. Sensorium's
``static_loader`` cannot be used as is: it looks for image ids under ``image_id`` / ``frame_image_id``,
and these files call them ``frame2_image_id``. The transforms are the same as Sensorium's:
``NeuroNormalizer`` on the file's training-set statistics (images z-scored with the mask-weighted
mean and std stored in the file, responses and behaviour divided by their std, pupil centre z-scored),
which is what neuro_data's ``Normalizer`` did for Fu et al.

The normalised scan is small (about 0.25 GB as float32), so it is transformed once and kept on the
GPU; ``CachedLoader`` then serves batches like a DataLoader with ``SubsetRandomSampler`` (train) or
``SubsetSequentialSampler`` (validation, test) would, without per-trial Python overhead.
"""

import os
from collections import OrderedDict, namedtuple

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from neuralpredictors.data.datasets import StaticImageSet
from neuralpredictors.data.transforms import NeuroNormalizer, ToTensor

DATA_KEYS = ("images", "responses", "behavior", "pupil_center")
Batch = namedtuple("Batch", DATA_KEYS)
from fu2026_letter_reply.paths import MOUSE_DATA as DEFAULT_DATA_DIR  # noqa: E402


def data_key_from_path(path):
    """static26426-11-19-preproc0-2.h5 -> 26426-11-19-0-2 (Sensorium's convention)."""
    return os.path.basename(path).split("static")[-1].split(".")[0].replace("preproc", "")


def load_dataset(path, cache_raw=True):
    dat = StaticImageSet(path, *DATA_KEYS, cache_raw=cache_raw)
    dat.transforms.extend([NeuroNormalizer(dat, stats_source="all"), ToTensor(False)])
    return dat


class CachedLoader:
    def __init__(self, tensors, idx, batch_size, shuffle, seed=None):
        self.tensors, self.idx, self.batch_size, self.shuffle = tensors, torch.as_tensor(idx), batch_size, shuffle
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def __len__(self):
        return (len(self.idx) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = self.idx[torch.randperm(len(self.idx), generator=self.generator)] if self.shuffle else self.idx
        for i in range(0, len(order), self.batch_size):
            sel = order[i:i + self.batch_size].to(self.tensors[0].device)
            yield Batch(*(t[sel] for t in self.tensors))


def scan_loaders(path, batch_size=125, seed=None, device="cuda"):
    """{tier: {data_key: loader}} for train / validation / test, plus the dataset."""
    dat = load_dataset(path)
    key = data_key_from_path(path)
    full = DataLoader(dat, batch_size=500, shuffle=False)
    tensors = [torch.cat(parts).float().to(device) for parts in zip(*[tuple(b) for b in full])]
    loaders = {}
    for tier in ("train", "validation", "test"):
        idx = np.where(dat.tiers == tier)[0]
        loaders[tier] = OrderedDict([(key, CachedLoader(tensors, idx, batch_size, shuffle=tier == "train",
                                                        seed=seed))])
    return loaders, dat


def reseed_train_sampler(loaders, seed):
    for loader in loaders["train"].values():
        loader.generator.manual_seed(seed)


def _item(path, name):
    # StaticImageSet.info / .neurons are broken in neuralpredictors 0.3.0 (AttributeHandler and
    # AttributeTransformer are not imported in statics/base.py), so read these fields with h5py.
    with h5py.File(path, "r") as f:
        return f[name][:]


def unit_ids(path):
    return _item(path, "neurons/unit_ids")


def aperture_radius(path):
    """Aperture radius per trial as a fraction of monitor width (0.2 = 48 deg aperture, 2 = full field)."""
    vals = _item(path, "item_info/frame2_aperture_r").astype(str)
    return np.array([float(v.split("'")[1]) if "Decimal" in v else float(v) for v in vals])


def training_means(loaders):
    """Mean normalised response per neuron and mean normalised pupil centre over training trials."""
    (loader,) = loaders["train"].values()
    idx = loader.idx.to(loader.tensors[0].device)
    responses, pupil = loader.tensors[1][idx], loader.tensors[3][idx]
    return responses.mean(0).cpu(), pupil.mean(0).cpu()


def mean_eye_and_behavior(loaders):
    """Mean normalised pupil centre (1 x 2) and behaviour (1 x 3) over training trials.

    These are the ``mu_eye`` / ``mu_beh`` that Fu et al.'s ``prepare_data`` returns (``transformed_mean``
    of the training set) for running the model at an average eye position and behavioural state.
    """
    (loader,) = loaders["train"].values()
    idx = loader.idx.to(loader.tensors[0].device)
    return loader.tensors[3][idx].mean(0, keepdim=True), loader.tensors[2][idx].mean(0, keepdim=True)
