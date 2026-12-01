"""Macaque front end: the Fu et al. Fig. 4 V1 twin (dualneuron) and Luca Baroni's published pipeline.

Modules: ``twin`` (the shipped twin and its seed sibling), ``compat`` (makes ``lucabaroni/center-surround`` importable),
``surround_opt`` (batched surround optimization), ``published`` (the published size definitions), ``ground_truth`` (the
null-model populations, Models A / B). Only this ``__init__`` is importable without dualneuron.

Image and unit constants, and Luca's stimulus grids converted to degrees. His grating code works on a
2.35-unit canvas for the 2.67-deg, 93-px image, so radii are r * 2.67/2.35 deg and spatial frequencies
f / (2.67/2.35) cycles/deg (the published Methods do the same conversion).
"""
import numpy as np

from fu2026_letter_reply.common.geometry import Geometry
from fu2026_letter_reply.common.units import InputUnits

GEOMETRY = Geometry(93, 93, 2.67 / 93)
UNITS = InputUnits(pixel_min=-1.7876, pixel_max=2.1919, gray=0.0)
CODE_TO_DEG = 2.67 / 2.35
DATASET = "fu2026_v1"

RADII_DEG = np.linspace(0.0, 2, 41) * CODE_TO_DEG            # run_neurons.py size-tuning grid
PHASES = np.linspace(0, 2 * np.pi, 37)[:-1]
ORIS = np.linspace(0, np.pi, 37)[:-1]
SFS_CPD = np.linspace(1, 6, 21) / CODE_TO_DEG                # find_preferred_grating_parameters grid used
AMPLITUDES = {"11": 0.2, "28": 0.5, "56": 1.0, "100": 1.7876}  # input units; 0.2 is the published contrast
