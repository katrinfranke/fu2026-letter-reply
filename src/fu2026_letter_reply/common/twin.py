"""What the shared analyses need from a digital twin. Each species implements it in its own package.

A twin is a set of model neurons in a fixed state (for the mouse: the mean training eye position and
behaviour), seen through one ``Geometry`` and one set of ``InputUnits``. ``responses`` takes images in model
input units. ``optimize_surrounds`` re-runs that species' published surround optimisation, optionally with
a region the surround may not use (the restricted-surround control).
"""
import numpy as np
import torch


class Twin:
    species = None
    geometry = None
    units = None
    px_origin = 0.5  # pixel-index -> degree convention (see Geometry.px_to_deg)
    device = "cuda"

    def responses(self, x, idx):
        """x: (B, 1, H, W) tensor in input units -> (B, len(idx)) responses of neurons ``idx``."""
        raise NotImplementedError

    def optimize_surrounds(self, idxs, meis, masks, allowed=None, objective="max"):
        """Composites (B, H, W) and responses (B,) of the species' published surround optimisation."""
        raise NotImplementedError

    def respond(self, images, idx, batch=512):
        """Responses (n_images, len(idx)) to a stack of images (n_images, H, W) in input units."""
        images = np.asarray(images, dtype=np.float32).reshape(-1, 1, self.geometry.height, self.geometry.width)
        out = []
        with torch.no_grad():
            for i in range(0, len(images), batch):
                out.append(self.responses(torch.as_tensor(images[i:i + batch], device=self.device), idx).cpu())
        return torch.cat(out).numpy()

    def respond_one(self, image, idx):
        return float(self.respond(np.asarray(image)[None], [idx])[0, 0])
