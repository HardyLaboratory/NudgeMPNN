"""Tier 2 — ProteinMPNN with the two biases that read the partial sequence.

Needs JAX, haiku and ColabDesign, which is why it is behind
``pip install 'nudgeMPNN[sampler]'``. The kernels themselves
(:mod:`nudgempnn.band` and :mod:`nudgempnn.motifs`) are in the core package and
run on numpy; what lives here is the decode loop that calls them.

Only ``sample.py`` is vendored from ColabDesign. The rest of
``colabdesign.mpnn``, including the weight pickles, is imported from the
installed package, so no model weights are redistributed.
"""

from __future__ import annotations

from .install import (apply_band_bias, apply_composition_bias,
                      backbone_weights, design_sequence, make_mpnn_model)
from .model import mk_biased_mpnn_model

__all__ = [
    "apply_band_bias",
    "apply_composition_bias",
    "backbone_weights",
    "design_sequence",
    "make_mpnn_model",
    "mk_biased_mpnn_model",
]
