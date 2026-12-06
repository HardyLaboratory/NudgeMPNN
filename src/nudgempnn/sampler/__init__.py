"""ProteinMPNN with the two biases that read the partial sequence.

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
                      backbone_weights, design_positions, design_sequence,
                      make_mpnn_model)

__all__ = [
    "apply_band_bias",
    "apply_composition_bias",
    "backbone_weights",
    "design_positions",
    "design_sequence",
    "make_mpnn_model",
    "mk_biased_mpnn_model",
]


def __getattr__(name):
    """Import the patched model only when something asks for it.

    Everything in :mod:`nudgempnn.sampler.install` runs on numpy and defers its
    own ColabDesign import into the one function that needs it, so a caller
    after ``design_sequence`` alone must not be made to install haiku. The
    patch itself still raises the usual ImportError when it is reached without
    one.
    """
    if name == "mk_biased_mpnn_model":
        from .model import mk_biased_mpnn_model

        return mk_biased_mpnn_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
