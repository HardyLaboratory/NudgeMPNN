"""A bias axis, and the static ``[L, 20]`` matrix built from a set of them.

An axis is a per-residue property, a masking rule and a weight — all data. A
new axis is a new entry in :data:`nudgempnn.properties.PROPERTY_VECTORS` plus a
spec, not new code.

Two of the four measured terms cannot live in a matrix fixed before decoding
starts, and :func:`build_bias_matrix` raises rather than quietly approximating
them:

* the **net charge band** is a running total over the sequence being decoded;
* a **liability motif** depends on what lands at the neighbouring position.

Both need the patched sampler in :mod:`nudgempnn.sampler`.
"""

from __future__ import annotations

import builtins
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .properties import (aggregate_value, mask_vector, property_vector,
                         RUNNING_AGGREGATE_VECTORS)

#: The weight at which each term was validated on its own, against the same
#: shared control decode of the same 624 backbones. In logit units.
#:
#: ``hyd`` surface hydrophobicity, penalise, ``exposed_non_interface``
#: ``ox``  oxidation-prone exposed M/W, penalise, ``exposed``
#: ``chg`` net charge, running band (-2, +2) e, ``non_interface``
#: ``mot`` liability motifs, decode-time kernel, all three classes
#:
#: ``esm`` is deliberately absent: it was not in that screen, so it has no
#: measured weight and a caller must state one. See :mod:`nudgempnn.esm`.
MEASURED_WEIGHTS = {"hyd": 3.0, "ox": 3.0, "chg": 1.0, "mot": 2.0}

#: The measured band on the binder's net charge, in elementary charges.
#:
#: Not the engine's shipped default of (-6, 0) e, which is on record as a bad
#: operating point: the design pool already arrives at -2.5 e, which is inside
#: it, so the band never fires.
MEASURED_CHARGE_BAND = (-2.0, 2.0)

#: Aggregate units at which the band's push saturates.
MEASURED_CHARGE_SCALE = 5.0

#: pH at which the charge band and the charge vector are evaluated.
MEASURED_CHARGE_PH = 7.4

#: Which terms go in the static matrix, and which need the patched sampler.
STATIC_TERMS = ("hyd", "ox")
SAMPLER_TERMS = ("chg", "mot")

#: Terms that are a per-position profile supplied from outside the geometry:
#: they go in the static matrix like :data:`STATIC_TERMS`, because they are
#: fixed before decoding starts, but they are not computed from the backbone
#: alone and carry their own install cost. See :mod:`nudgempnn.esm`.
PROFILE_TERMS = ("esm",)

TERMS = STATIC_TERMS + SAMPLER_TERMS + PROFILE_TERMS

#: Terms that can be written into a matrix fixed before decoding starts.
EXPORTABLE_TERMS = STATIC_TERMS + PROFILE_TERMS

#: One-line description of each term, for ``nudgempnn terms``.
TERM_NOTES = {
    "hyd": "surface hydrophobicity, away from the interface (static matrix)",
    "ox": "oxidation-prone exposed methionine and tryptophan (static matrix)",
    "chg": "net charge held in a band, measured while decoding (needs the sampler)",
    "mot": "deamidation NG/NS/NT, isomerisation DG/DP, sequon N-X-S/T (needs the sampler)",
    "esm": "ESM-2 masked-marginal preference, from the arriving sequence "
           "(static matrix; needs the esm extra and converted weights)",
}


@dataclass
class BiasAxis:
    """One composition axis of the per-position bias.

    Args:
        property: key into :data:`nudgempnn.properties.PROPERTY_VECTORS`. The
            direction in residue space the bias pushes along.
        weight: strength in logit units. 0 disables the axis entirely.
        mask: key into :data:`nudgempnn.properties.MASK_RULES`.
        mode: ``"penalise"`` subtracts ``weight * mask[i] * property[a]``, so a
            high-property residue is discouraged wherever the mask is on.
            ``"band"`` measures ``aggregate`` over the designed chain and pushes
            only if it sits outside ``target``, in the direction that closes the
            gap. When ``aggregate`` is linear in composition it is measured on
            the sequence being decoded and needs the patched sampler.
            ``"repel_band"`` is the inverse: it pushes only if the aggregate
            sits *inside* ``target``, out through the ``prefer`` edge. It is
            measured on the sequence the backbone arrived with, because its one
            use — the isoelectric point — is not linear in composition.
            ``"profile"`` adds ``weight * mask[i] * profile[i, a]``: a
            per-position preference supplied by the caller, and the only mode
            whose sign is positive, because a profile states what is *wanted*.
            ``property`` is unused in that mode, and no profile is shipped with
            this package — supply your own, from a PSSM or a language model.
        profile: ``[L, 20]`` per-position preference, ``"profile"`` mode only.
            Centre it yourself: a per-position constant is invisible to the
            sampler's softmax but not to a reader of the matrix.
        aggregate: key into :data:`nudgempnn.properties.AGGREGATES`, for the
            band modes. Defaults to ``property``. Kept separate because the
            quantity being banded is not always a linear function of
            composition — the isoelectric point is a root of the titration
            curve, while the bias that moves it is still the charge vector.
        target: ``(low, high)`` band on the aggregate, band modes only.
        scale: aggregate units at which the push saturates.
        prefer: which edge ``"repel_band"`` escapes through — ``"low"``,
            ``"high"`` or ``"nearest"``.
        property_kwargs: passed to the property-vector factory and to the
            aggregate, e.g. ``ph``.
    """

    property: str | None = None
    weight: float = 0.0
    mask: str = "exposed_non_interface"
    mode: str = "penalise"
    profile: np.ndarray | None = None
    label: str | None = None
    aggregate: str | None = None
    target: tuple[float, float] | None = None
    scale: float = 5.0
    prefer: str = "low"
    property_kwargs: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.mode not in ("penalise", "band", "repel_band", "profile"):
            raise ValueError(f"unknown mode {self.mode!r}")
        zero = {"exposure": np.zeros(1, np.float32),
                "interface": np.zeros(1, np.float32)}
        if self.mode == "profile":
            if self.weight and self.profile is None:
                raise ValueError("a profile-mode axis needs a profile matrix")
            if self.profile is not None and np.asarray(self.profile).shape[-1] != 20:
                raise ValueError(
                    f"profile must be [L, 20]; got {np.asarray(self.profile).shape}")
            mask_vector(self.mask, zero)
            return
        if self.property is None:
            raise ValueError(f"a {self.mode} axis needs a property")
        if self.mode != "penalise":
            if self.target is None:
                raise ValueError(
                    f"axis {self.property!r} in {self.mode} mode needs a target")
            if self.target[0] > self.target[1]:
                raise ValueError(
                    f"axis {self.property!r} has an inverted target {self.target!r}")
            if self.prefer not in ("low", "high", "nearest"):
                raise ValueError(f"unknown prefer {self.prefer!r}")
            aggregate_value(self.aggregate or self.property,
                            np.zeros(20, np.float32), **self.property_kwargs)
        property_vector(self.property, **self.property_kwargs)
        mask_vector(self.mask, zero)

    # ``builtins.property`` because this class has a FIELD called ``property``,
    # which shadows the builtin inside the class body. The bare decorator
    # resolves to that field's default of None and raises at import time.
    @builtins.property
    def name(self) -> str:
        return self.label or self.aggregate or self.property or self.mode


def is_running_band(axis: BiasAxis) -> bool:
    """True if ``axis`` is a band on an aggregate tracked during decoding.

    Such an axis needs the patched sampler and is not part of the static matrix.
    """
    return (axis.mode == "band"
            and (axis.aggregate or axis.property) in RUNNING_AGGREGATE_VECTORS)


def build_bias_matrix(
    axes: Sequence[BiasAxis],
    weights: dict,
    reference_onehot=None,
) -> np.ndarray:
    """``[L, 20]`` additive logit bias over the designed positions.

    Args:
        axes: composition axes. Axes at weight 0 contribute nothing, so an
            all-zero configuration returns an exactly zero matrix and sampling
            is the stock computation.
        weights: ``exposure`` and ``interface``, from
            :func:`nudgempnn.geometry.position_weights`.
        reference_onehot: ``[L, 20]`` one-hot of the sequence the backbone
            arrives with. ``repel_band`` axes measure their aggregate on it,
            because the isoelectric point has no partial sum to track during
            decoding. Required if any axis uses ``repel_band``.

    Raises ``ValueError`` for an axis :func:`is_running_band` accepts: its
    aggregate is measured on the sequence being decoded, so it has no entry in a
    matrix fixed before decoding starts.

    Sign convention: the matrix is **added** to the logits, so a negative entry
    discourages that residue at that position. A positive ``push`` lowers the
    aggregate, a negative one raises it.
    """
    L = int(np.asarray(weights["exposure"]).shape[0])
    bias = np.zeros((L, 20), dtype=np.float32)

    for axis in axes:
        if not axis.weight:
            continue
        if is_running_band(axis):
            raise ValueError(
                f"a {axis.aggregate or axis.property!r} band is measured on the "
                "sequence being decoded, so it cannot go in a static matrix; "
                "install it with nudgempnn.sampler")
        mask = mask_vector(axis.mask, weights)

        if axis.mode == "profile":
            prof = np.asarray(axis.profile, dtype=np.float32)
            if prof.shape != (L, 20):
                raise ValueError(
                    f"profile axis has shape {prof.shape}, expected {(L, 20)}")
            bias += axis.weight * mask[:, None] * prof
            continue

        prop = property_vector(axis.property, **axis.property_kwargs)

        if axis.mode == "penalise":
            push = 1.0
        else:
            if reference_onehot is None:
                raise ValueError("band-mode axis needs reference_onehot")
            counts = np.asarray(reference_onehot, np.float32).sum(0)
            value = aggregate_value(axis.aggregate or axis.property, counts,
                                    **axis.property_kwargs)
            low, high = axis.target

            if axis.mode == "band":
                gap = value - min(max(value, low), high)
            elif not (low < value < high):
                gap = 0.0                       # already outside, nothing to do
            elif axis.prefer == "low" or (axis.prefer == "nearest"
                                          and value - low <= high - value):
                gap = value - low               # walk down and out
            else:
                gap = value - high              # walk up and out

            if gap == 0.0:
                continue
            push = float(np.tanh(abs(gap) / axis.scale) * np.sign(gap))

        bias += -axis.weight * push * mask[:, None] * prop[None, :]

    return bias


# --- the four measured terms -------------------------------------------------

def term_axis(
    term: str,
    weight: float | None = None,
    ph: float = MEASURED_CHARGE_PH,
    charge_band: tuple[float, float] = MEASURED_CHARGE_BAND,
    charge_scale: float = MEASURED_CHARGE_SCALE,
) -> BiasAxis:
    """The :class:`BiasAxis` for one of the measured terms.

    ``weight`` defaults to the weight the term was validated at. ``"mot"`` is
    not an axis — it is a decode-time kernel with its own weights — so it raises
    here; use :func:`nudgempnn.motifs.resolve_motifs`.
    """
    if term == "esm":
        raise ValueError(
            "'esm' needs a sequence to score, which this function does not "
            "take; see nudgempnn.esm.esm_axis, or pass esm_sequence= to "
            "axes_for_terms")
    if weight is None:
        weight = MEASURED_WEIGHTS[term]
    if term == "hyd":
        return BiasAxis(property="hydrophobicity", weight=weight,
                        mask="exposed_non_interface", mode="penalise",
                        label="hyd")
    if term == "ox":
        return BiasAxis(property="oxidation", weight=weight, mask="exposed",
                        mode="penalise", label="ox")
    if term == "chg":
        return BiasAxis(property="charge", weight=weight, mask="non_interface",
                        mode="band", target=tuple(charge_band),
                        scale=charge_scale, property_kwargs={"ph": ph},
                        label="chg")
    if term == "mot":
        raise ValueError(
            "'mot' is a decode-time kernel, not a bias axis; see "
            "nudgempnn.motifs.resolve_motifs")
    raise KeyError(f"unknown term {term!r}; known: {sorted(TERMS)}")


def axes_for_terms(
    terms: Iterable[str],
    weights: dict | None = None,
    esm_sequence: str | None = None,
    esm_kwargs: dict | None = None,
    **kwargs,
) -> list[BiasAxis]:
    """Axes for the named terms, at the measured weights unless overridden.

    ``"mot"`` is skipped: it is a decode-time kernel, not an axis, and
    :func:`nudgempnn.motifs.resolve_motifs` owns it.

    ``"esm"`` is built from ``esm_sequence`` -- the designed chain's sequence as
    the backbone arrives with it -- and costs one ESM-2 pass per position, so it
    is only computed when the term is asked for at a non-zero weight.
    ``esm_kwargs`` is passed through to :func:`nudgempnn.esm.esm_axis`
    (``mask``, ``model_name``, ``weights_dir``, ``dtype``, ``mode``, ``floor``,
    ``profile``). It has no measured weight, so ``weights["esm"]`` is required.
    """
    weights = weights or {}
    terms = list(terms)                 # may be a generator; iterated twice
    out = [term_axis(t, weights.get(t), **kwargs)
           for t in terms if t not in ("mot", "esm")]

    if "esm" in terms:
        from .esm import esm_axis               # heavy; only on request

        esm_kwargs = dict(esm_kwargs or {})
        weight = weights.get("esm")
        if weight is None:
            raise ValueError(
                "'esm' has no measured weight -- it was not in the screen the "
                "other four terms were scored on -- so pass one explicitly, "
                "e.g. axes_for_terms(['esm'], weights={'esm': 1.0})")
        if weight and esm_sequence is None and esm_kwargs.get("profile") is None:
            raise ValueError(
                "'esm' at weight %g needs esm_sequence (or a precomputed "
                "profile= in esm_kwargs) to score" % weight)
        out.append(esm_axis(esm_sequence, weight=weight, **esm_kwargs))

    return out


def describe(axes: Iterable[BiasAxis], motif_weights: dict | None = None) -> str:
    """One-line summary of what is switched on, for a run log."""
    parts = [f"{a.name}(w={a.weight:g},{a.mask})" for a in axes if a.weight]
    parts += [f"motif:{k}(w={v:g})"
              for k, v in (motif_weights or {}).items() if v]
    return ", ".join(parts) if parts else "none"
