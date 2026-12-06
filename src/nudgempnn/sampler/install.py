"""Install the bias on a prepped ColabDesign ProteinMPNN model.

The designed chain is named by its chain ID (``design_chain``) and looked up in
the prepped model, so it can sit anywhere in ``prep_inputs(chain=...)``: first,
last or in between.

Two traps, both of which fail silently if ignored.

**Add to the bias matrix, do not replace it.** ``prep_inputs`` writes two things
into ``_inputs["bias"]``: ``omit_AAs`` as ``-1e6`` and the fixed-position pins
as ``+1e7``. Replacing the matrix drops both, and the only symptom is an omitted
residue quietly reappearing. A bias of a few logit units cannot outvote either,
so adding is safe.

**``prep_inputs`` fixes nothing unless told to.** Without ``fix_pos``, the target
chain gets redesigned too.
"""

from __future__ import annotations

import numpy as np

from ..alphabet import AF_ALPHABET
from ..axes import build_bias_matrix, is_running_band
from ..band import build_band_arrays
from ..bias import band_specs
from ..geometry import (INTERFACE_CUTOFF, MASK_TEMPERATURE, SURFACE_CUTOFF,
                        position_weights)


def design_positions(mpnn_model, design_chain: str) -> np.ndarray:
    """Row indices of ``design_chain`` in a prepped model's whole-complex arrays.

    ColabDesign keeps each residue's chain ID in ``pdb["idx"]["chain"]``, so this
    does not depend on where the chain sits in ``prep_inputs(chain=...)``.
    """
    chains = np.asarray(mpnn_model.pdb["idx"]["chain"])
    positions = np.flatnonzero(chains == design_chain)
    if positions.size == 0:
        raise ValueError(
            f"chain {design_chain!r} is not in the prepped model, which has "
            f"{sorted(set(chains.tolist()))}; name it in prep_inputs(chain=...)")
    return positions


def backbone_weights(
    mpnn_model,
    design_chain: str,
    temperature: float = MASK_TEMPERATURE,
    surface_cutoff: float = SURFACE_CUTOFF,
    interface_cutoff: float = INTERFACE_CUTOFF,
) -> dict:
    """Exposure and interface weights for the designed rows of a prepped model.

    ``mpnn_model._inputs["X"]`` is ``[L, 4, 3]`` in N, CA, C, O order, which is
    all the geometry the masks need.
    """
    X = np.asarray(mpnn_model._inputs["X"], dtype=np.float32)
    design = design_positions(mpnn_model, design_chain)
    target = np.setdiff1d(np.arange(X.shape[0]), design)
    n, ca, c = X[:, 0], X[:, 1], X[:, 2]
    if target.size > 0:
        weights = position_weights(
            n[design], ca[design], c[design],
            n[target], ca[target], c[target],
            temperature=temperature, surface_cutoff=surface_cutoff,
            interface_cutoff=interface_cutoff)
    else:
        weights = position_weights(
            n[design], ca[design], c[design], temperature=temperature,
            surface_cutoff=surface_cutoff, interface_cutoff=interface_cutoff)
    return {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}


def design_sequence(mpnn_model, design_chain: str) -> str:
    """The designed chain's sequence as the prepped model arrives with it.

    ``_inputs["S"]`` is in AlphaFold order at this point — ``_aa_convert``
    translates to ProteinMPNN's order only when the sampler runs — so
    :data:`nudgempnn.alphabet.AF_ALPHABET` indexes it directly. The 21st column
    is the unknown residue, which prints as ``X`` rather than as the last amino
    acid of the alphabet.
    """
    S = np.asarray(mpnn_model._inputs["S"], dtype=np.int32)[
        design_positions(mpnn_model, design_chain)]
    return "".join(AF_ALPHABET[i] for i in np.clip(S, 0, 20))


def apply_composition_bias(
    mpnn_model,
    axes,
    design_chain: str,
    temperature: float = MASK_TEMPERATURE,
    surface_cutoff: float = SURFACE_CUTOFF,
    interface_cutoff: float = INTERFACE_CUTOFF,
):
    """Add the static composition bias to a prepped model's ``bias`` input.

    Must be called after ``prep_inputs``. Positions listed in ``fix_pos`` get
    exactly zero, because their residue is not being chosen. Axes that
    :func:`nudgempnn.axes.is_running_band` accepts are skipped here and
    installed by :func:`apply_band_bias` instead.

    Returns the ``[L, 20]`` delta that was added, or ``None`` when the bias works
    out identically zero — in which case ``bias`` is not touched at all and
    sampling is the stock computation. That covers both "every axis is at weight
    0" and "an axis is configured but currently inert", which a ``repel_band``
    axis is whenever the design already sits where it should.
    """
    static = [a for a in axes if not is_running_band(a)]
    if not any(a.weight for a in static):
        return None

    L = int(np.asarray(mpnn_model._inputs["X"]).shape[0])
    design = design_positions(mpnn_model, design_chain)

    weights = backbone_weights(mpnn_model, design_chain, temperature,
                               surface_cutoff, interface_cutoff)
    S = np.asarray(mpnn_model._inputs["S"], dtype=np.int32)[design]
    reference = np.eye(21, dtype=np.float32)[np.clip(S, 0, 20)][:, :20]

    delta = np.zeros((L, 20), dtype=np.float32)
    delta[design] = build_bias_matrix(static, weights, reference)

    fix_pos = mpnn_model._inputs.get("fix_pos")
    if fix_pos is not None and len(np.asarray(fix_pos)) > 0:
        delta[np.asarray(fix_pos, dtype=np.int32)] = 0.0

    if not delta.any():
        return None

    mpnn_model._inputs["bias"] = np.asarray(
        mpnn_model._inputs["bias"], dtype=np.float32) + delta
    return delta


def apply_band_bias(
    mpnn_model,
    axes,
    design_chain: str,
    temperature: float = MASK_TEMPERATURE,
    surface_cutoff: float = SURFACE_CUTOFF,
    interface_cutoff: float = INTERFACE_CUTOFF,
):
    """Install the running-aggregate bands of ``axes`` on a prepped model.

    Must be called after ``prep_inputs``, and on a model built by
    :func:`make_mpnn_model` with the same axes, because the band is read inside
    the decode loop and only the patched sampler has that hook.

    Returns the installed arrays, or ``None`` when no axis is a running band at
    a non-zero weight — in which case nothing is installed and sampling takes
    the stock code path.
    """
    if not any(a.weight and is_running_band(a) for a in axes):
        return None
    if not hasattr(mpnn_model, "set_band_bias"):
        raise TypeError(
            "a running band needs the patched sampler; build the model with "
            "nudgempnn.sampler.make_mpnn_model(axes=axes, ...)")

    L = int(np.asarray(mpnn_model._inputs["X"]).shape[0])
    weights = backbone_weights(mpnn_model, design_chain, temperature,
                               surface_cutoff, interface_cutoff)

    specs = band_specs(axes, weights, total_length=L,
                       design_positions=design_positions(mpnn_model,
                                                         design_chain),
                       fix_pos=mpnn_model._inputs.get("fix_pos"))
    arrays = build_band_arrays(specs)
    if arrays is None:
        return None
    mpnn_model.set_band_bias(arrays)
    return arrays


def make_mpnn_model(axes=(), motif_arrays=None, **kwargs):
    """Build a ProteinMPNN model, patched only if an in-sampler bias is in use.

    The patched sampler is needed for a motif bias and for any axis
    :func:`nudgempnn.axes.is_running_band` accepts. Without either, this is
    ``colabdesign.mpnn.mk_mpnn_model``, unchanged.
    """
    needs_band = any(a.weight and is_running_band(a) for a in axes)
    if motif_arrays is None and not needs_band:
        from colabdesign.mpnn import mk_mpnn_model
        return mk_mpnn_model(**kwargs)

    from .model import mk_biased_mpnn_model
    model = mk_biased_mpnn_model(**kwargs)
    if motif_arrays is not None:
        model.set_motif_bias(motif_arrays)
    return model
