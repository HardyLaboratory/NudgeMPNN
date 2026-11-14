"""The residue properties a bias pushes along, and the aggregates it bands.

Every vector here is ``[20]`` indexed by :data:`nudgempnn.alphabet.RESTYPES`,
which is AlphaFold order. The permutation into ProteinMPNN order happens once,
at export, in :mod:`nudgempnn.alphabet`.

Adding a property is an entry in :data:`PROPERTY_VECTORS`. Adding an aggregate
is an entry in :data:`AGGREGATES`, plus one in
:data:`RUNNING_AGGREGATE_VECTORS` if it is linear in composition.
"""

from __future__ import annotations

import numpy as np

from .alphabet import RESTYPES

#: Rosetta's ``is_apolar()`` plus the explicit F/W/Y additions BindCraft makes
#: in its ``Surface_Hydrophobicity`` filter. A, C, F, G, I, L, M, P, V, W, Y
#: count as apolar; D, E, H, K, N, Q, R, S, T do not.
APOLAR = set("ACFGILMPVWY")

#: Residues carrying a formal charge at neutral pH, before the histidine term.
_FORMAL_CHARGE = {"K": 1.0, "R": 1.0, "D": -1.0, "E": -1.0}

#: Side chains oxidised in storage.
_OXIDISABLE = set("MW")


def apolar_vector() -> np.ndarray:
    """``[20]`` indicator of the apolar residues."""
    return np.array([1.0 if aa in APOLAR else 0.0 for aa in RESTYPES],
                    dtype=np.float32)


def charge_vector(ph: float = 7.4, his_pka: float = 6.0) -> np.ndarray:
    """``[20]`` net charge per residue at ``ph``, in elementary charges.

    Lysine, arginine, aspartate and glutamate are treated as fully ionised.
    Histidine is fractional, from Henderson-Hasselbalch — 0.04 e at pH 7.4, 0.5
    e at its pKa — which is what makes a formulation-pH band meaningful rather
    than a step.
    """
    his = 1.0 / (1.0 + 10.0 ** (ph - his_pka))
    return np.array([_FORMAL_CHARGE.get(aa, his if aa == "H" else 0.0)
                     for aa in RESTYPES], dtype=np.float32)


def oxidation_vector() -> np.ndarray:
    """``[20]`` indicator of methionine and tryptophan."""
    return np.array([1.0 if aa in _OXIDISABLE else 0.0 for aa in RESTYPES],
                    dtype=np.float32)


#: Property vectors over AlphaFold residue order.
PROPERTY_VECTORS = {
    "hydrophobicity": apolar_vector,
    "charge": charge_vector,
    "oxidation": oxidation_vector,
}


def property_vector(name: str, **kwargs) -> np.ndarray:
    if name not in PROPERTY_VECTORS:
        raise KeyError(
            f"unknown property {name!r}; known: {sorted(PROPERTY_VECTORS)}")
    return np.asarray(PROPERTY_VECTORS[name](**kwargs), dtype=np.float32)


# --- aggregates: the quantity a band is measured on --------------------------
#
# A band axis needs two different things, and they are not always the same
# vector: the *quantity* being held inside or pushed out of a band, and the
# *direction* in residue space that moves it. For net charge the two coincide.
# For the isoelectric point they do not -- pI is a root of the titration curve,
# not a linear function of composition -- so the two are specified separately.

#: Bjellqvist pKa set, matching Biopython's ``IsoelectricPoint`` defaults, so
#: the value can be cross-checked against an independent implementation.
#: Biopython additionally applies a position-specific correction for the actual
#: N- and C-terminal residues; this works from composition alone, which is all a
#: static bias matrix has, so the two agree to a few hundredths of a pH unit
#: rather than exactly.
_PKA_POSITIVE = {"Nterm": 7.5, "K": 10.0, "R": 12.0, "H": 5.98}
_PKA_NEGATIVE = {"Cterm": 3.55, "D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}


def titration_charge(counts, ph: float) -> float:
    """Net charge of a composition at ``ph``, in e, including both termini."""
    by_aa = dict(zip(RESTYPES, np.asarray(counts, dtype=np.float64)))
    total = 0.0
    for aa, pka in _PKA_POSITIVE.items():
        n = 1.0 if aa == "Nterm" else by_aa.get(aa, 0.0)
        total += n / (1.0 + 10.0 ** (ph - pka))
    for aa, pka in _PKA_NEGATIVE.items():
        n = 1.0 if aa == "Cterm" else by_aa.get(aa, 0.0)
        total -= n / (1.0 + 10.0 ** (pka - ph))
    return float(total)


def isoelectric_point(counts, **_) -> float:
    """pH at which the composition carries no net charge. Bisection, 0 to 14."""
    low, high = 0.0, 14.0
    for _iteration in range(60):
        mid = 0.5 * (low + high)
        if titration_charge(counts, mid) > 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def net_charge(counts, ph: float = 7.4, **_) -> float:
    """Net charge of a composition in e, on the vector the bias pushes along."""
    return float(np.asarray(counts, dtype=np.float32) @ charge_vector(ph=ph))


#: Aggregates a band can be measured on.
AGGREGATES = {
    "charge": net_charge,
    "pi": isoelectric_point,
}

#: The subset of :data:`AGGREGATES` that is a *linear* function of composition,
#: mapped to the ``[20]`` vector whose dot product with the residue counts is
#: the aggregate. Only these can be tracked on a partially decoded sequence,
#: because only these have a partial sum: the isoelectric point is a root of
#: the titration curve, not a sum over residues. A band on one of these runs
#: inside the decode loop and needs the patched sampler; a band on any other
#: aggregate is measured on the sequence the backbone arrived with, which
#: ProteinMPNN does not carry forward.
RUNNING_AGGREGATE_VECTORS = {
    "charge": charge_vector,
}


def aggregate_value(name: str, counts, **kwargs) -> float:
    if name not in AGGREGATES:
        raise KeyError(f"unknown aggregate {name!r}; known: {sorted(AGGREGATES)}")
    return float(AGGREGATES[name](counts, **kwargs))


def aggregate_vector(name: str, **kwargs) -> np.ndarray:
    """``[20]`` per-residue contribution to a linear aggregate."""
    if name not in RUNNING_AGGREGATE_VECTORS:
        raise KeyError(
            f"aggregate {name!r} is not linear in composition; known linear "
            f"aggregates: {sorted(RUNNING_AGGREGATE_VECTORS)}")
    return np.asarray(RUNNING_AGGREGATE_VECTORS[name](**kwargs), dtype=np.float32)


# --- masking rules -----------------------------------------------------------

#: Rules over the weights returned by
#: :func:`nudgempnn.geometry.position_weights`. Each maps to a ``[L]`` weight.
#:
#: Which rule is used is not a detail. In the pilot, whether the interface was
#: excluded was the difference between a developability nudge and a term that
#: stripped 12.8 points of interface hydrophobicity: the hydrophobic effect is
#: the dominant driver of interface affinity, so hydrophobicity is wanted
#: exactly where it is buried on binding and unwanted everywhere else.
MASK_RULES = {
    "exposed_non_interface": lambda w: w["exposure"] * (1.0 - w["interface"]),
    "non_interface": lambda w: 1.0 - w["interface"],
    "exposed": lambda w: w["exposure"],
    "buried": lambda w: 1.0 - w["exposure"],
    "interface": lambda w: w["interface"],
    "all": lambda w: np.ones_like(w["exposure"]),
}


def mask_vector(name: str, weights: dict) -> np.ndarray:
    if name not in MASK_RULES:
        raise KeyError(f"unknown mask rule {name!r}; known: {sorted(MASK_RULES)}")
    return np.asarray(MASK_RULES[name](weights), dtype=np.float32)


def residue_counts(sequence: str) -> np.ndarray:
    """``[20]`` residue counts of ``sequence``, in AlphaFold order.

    Anything outside the 20 standard amino acids is ignored.
    """
    index = {aa: i for i, aa in enumerate(RESTYPES)}
    counts = np.zeros(20, dtype=np.float32)
    for aa in sequence.upper():
        if aa in index:
            counts[index[aa]] += 1.0
    return counts
