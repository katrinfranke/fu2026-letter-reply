"""Model input units: the grey level, the pixel range, and Michelson contrast.

Both twins see z-scored pixels: input = (pixel - norm_mean) / norm_std. Stimuli are drawn around ``gray``
(input 0, the normalisation mean, which is also the background of the published MEIs and surrounds), and
contrast is Michelson contrast relative to that grey: an amplitude of ``gray - pixel_min`` takes the
grating down to black, i.e. 100%.

The macaque range (-1.7876, 2.1919) is the one in Luca's code; at it the published size-tuning contrast
0.2 is 11% Michelson. The mouse range follows from the scan's training statistics (black 0, white 255).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class InputUnits:
    pixel_min: float
    pixel_max: float
    gray: float = 0.0

    @property
    def full_amplitude(self):
        """Amplitude of a 100% Michelson grating around ``gray``."""
        return self.gray - self.pixel_min

    @property
    def mid(self):
        """Middle of the pixel range (the background of Luca's sparse noise)."""
        return (self.pixel_min + self.pixel_max) / 2

    def amplitude(self, michelson):
        return michelson * self.full_amplitude

    def michelson(self, amplitude):
        return amplitude / self.full_amplitude

    @classmethod
    def from_normalisation(cls, norm_mean, norm_std, black=0.0, white=255.0):
        return cls(pixel_min=(black - norm_mean) / norm_std, pixel_max=(white - norm_mean) / norm_std)


def mei_rms_contrast(mei, mask):
    """RMS contrast of an MEI inside its (soft) mask, in input units: the mask-weighted standard deviation
    about the mask-weighted mean, as Fu et al.'s compute_mei_mask (mei_std)."""
    import numpy as np
    w = np.asarray(mask, float)
    m = (mei * w).sum() / w.sum()
    return float(np.sqrt((((mei - m) ** 2) * w).sum() / w.sum()))


def equal_rms_amplitude(rms):
    """Peak amplitude of a sinusoid with RMS contrast ``rms``. Gratings and sparse-noise dots shown "at MEI
    contrast" use this amplitude around grey."""
    return float(2 ** 0.5 * rms)
