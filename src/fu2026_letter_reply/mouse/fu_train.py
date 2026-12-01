"""Training Fu et al.'s architecture (static-networks) with our training loop, for the null-model twins.

The network is built from a scan's Fu configuration (fu2026_letter_reply.mouse.fu_model.build_network: Gaussian-Laplace
core, pyramid readout without downsampling, MLP shifter, MLP modulator, ELU+1). Initialisation and objective follow
staticnet_mei ``TrainConfig.Default.train``:

- readout bias = mean training response - 1 (``readout.initialize(mu_dict)``); ``core.initialize()``;
  ``shifter.initialize(bias=-mean pupil centre)`` and ``modulator.initialize()``. Fu's MLP shifter and modulator
  ignore these (their loops look for nn.Linear among ``parameters()`` and find none), so their layers keep
  PyTorch's default initialisation; that is reproduced by calling the same methods.
- loss: mean Poisson loss (= attorch ``PoissonLoss``) + ``core.regularizer()`` + ``readout.regularizer(key)``
  + shifter and modulator regularisers (both gamma 0 in Fu's configuration).
- Adam at 0.005 then 0.001, early stopping on mean validation correlation (patience 10, restore best), at most
  500 epochs, batch 60 (Fu's TrainConfig for these models), shifter and modulator on during training.

``FuTrainable`` gives the network the call and ``regularizer`` that fu2026_letter_reply.mouse.train expects, so the loop
is ours (same structure as Fu's). Data: our loaders (StaticImageSet + NeuroNormalizer), whose normalisation matches
Fu's TrainStats flags (images z-scored, responses / SD, eye position z-scored, behaviour / SD).
"""
from collections import OrderedDict

import torch

from fu2026_letter_reply.mouse.fu_model import build_network

FU_TRAIN = dict(batch_size=60, schedule=(0.005, 0.001), max_epoch=500, patience=10)
FU_SEEDS = (1009, 1215, 2606, 99999)


class FuTrainable(torch.nn.Module):
    def __init__(self, net, data_key):
        super().__init__()
        self.net, self.data_key = net, data_key

    def forward(self, images, data_key=None, behavior=None, pupil_center=None):
        return self.net(images, data_key or self.data_key, eye_pos=pupil_center, behavior=behavior)

    def regularizer(self, data_key=None):
        k = data_key or self.data_key
        n = self.net
        return (n.core.regularizer() + n.readout.regularizer(k)
                + (n.shifter.regularizer(k) if n.shift else 0) + (n.modulator.regularizer(k) if n.modulate else 0))


def build_fu_trainable(config, data_key, n_neurons, mean_response, mean_pupil):
    """Fu's network for ``n_neurons`` with Fu's initialisation; ``mean_response`` (n,), ``mean_pupil`` (2,) in
    normalised units (tensors)."""
    net = build_network(config, data_key, n_neurons)
    net.readout.initialize(OrderedDict([(data_key, torch.as_tensor(mean_response, dtype=torch.float32))]))
    net.core.initialize()
    net.shifter.initialize(bias={data_key: -torch.as_tensor(mean_pupil, dtype=torch.float32)})
    net.modulator.initialize()
    net.shift, net.modulate = True, True
    return FuTrainable(net, data_key)
