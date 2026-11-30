"""The two residue orders, and the permutation between them.

This is the module that stops the one error in this package that nothing
downstream can detect.

Official ProteinMPNN indexes its logits in ``ACDEFGHIKLMNPQRSTVWYX``
(``protein_mpnn_utils.py``, and the same string in ColabDesign at
``colabdesign/mpnn/model.py``). ColabDesign's ``bias`` input is in AlphaFold
order, ``ARNDCQEGHILKMFPSTWYVX``, 20 wide and zero-padded to 21 inside.

Hand a bias matrix to the wrong one and it still runs, still has a plausible
shape, and biases the wrong residues: a matrix written in ProteinMPNN order and
read as AlphaFold order puts the **cysteine** column onto **arginine**, because
index 1 is C in one order and R in the other. Nothing downstream can detect it,
so :func:`af_to_mpnn` owns the permutation and ``tests/test_alphabet.py`` is the
first test in the suite.
"""

from __future__ import annotations

import numpy as np

#: ProteinMPNN's residue order. ``X`` is the 21st (unknown) column.
MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

#: ColabDesign / AlphaFold residue order.
AF_ALPHABET = "ARNDCQEGHILKMFPSTWYVX"

#: The 20 standard amino acids, used to expand a negated ``residues`` spec.
STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"

#: The 20 standard amino acids in ColabDesign's order. Every property vector and
#: every ``[L, 20]`` matrix in this package is indexed by this.
RESTYPES = list(AF_ALPHABET[:20])

#: ``AF_TO_MPNN[j]`` is the AlphaFold-order index of the residue ProteinMPNN
#: holds at index ``j``. Read a vector in AlphaFold order at these indices to
#: get it in ProteinMPNN order.
AF_TO_MPNN = tuple(AF_ALPHABET.index(a) for a in MPNN_ALPHABET)

#: The inverse of :data:`AF_TO_MPNN`.
MPNN_TO_AF = tuple(MPNN_ALPHABET.index(a) for a in AF_ALPHABET)


def _pad_to_21(arr: np.ndarray) -> np.ndarray:
    """Zero-pad a 20-wide last axis to 21. The unknown column ``X`` gets 0."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape[-1] == 21:
        return arr
    if arr.shape[-1] != 20:
        raise ValueError(
            f"expected a last axis of 20 or 21 residues, got {arr.shape[-1]}")
    pad = [(0, 0)] * (arr.ndim - 1) + [(0, 1)]
    return np.pad(arr, pad)


def _check_alphabet(alphabet: str) -> None:
    """Refuse an order that is not a permutation of the 21 columns.

    The numbers in a bias row carry no label, so a matrix in the wrong order
    cannot be detected. An ``alphabet`` string can be, and it is the only place
    a caller states an order.
    """
    if sorted(alphabet) != sorted(MPNN_ALPHABET):
        raise ValueError(
            f"alphabet must be a permutation of {MPNN_ALPHABET!r}, "
            f"got {alphabet!r}")


def af_to_mpnn(vector, alphabet: str = MPNN_ALPHABET) -> np.ndarray:
    """Re-index the last axis from AlphaFold order to ProteinMPNN order.

    Takes ``[..., 20]`` or ``[..., 21]`` and returns ``[..., 21]``. The unknown
    column ``X`` is 0 for a 20-wide input. This is the same permutation
    ColabDesign's ``_aa_convert`` applies to ``S`` and ``bias``.
    """
    _check_alphabet(alphabet)
    padded = _pad_to_21(vector)
    index = [AF_ALPHABET.index(a) for a in alphabet]
    return padded[..., index]


def mpnn_to_af(vector, alphabet: str = MPNN_ALPHABET) -> np.ndarray:
    """Re-index the last axis from ProteinMPNN order to AlphaFold order.

    Takes ``[..., 21]`` and returns ``[..., 21]``. The inverse of
    :func:`af_to_mpnn`, so a round trip is the identity.
    """
    _check_alphabet(alphabet)
    padded = _pad_to_21(vector)
    index = [alphabet.index(a) for a in AF_ALPHABET]
    return padded[..., index]


def residue_indicator(residues: str, alphabet: str = MPNN_ALPHABET) -> np.ndarray:
    """``[len(alphabet)]`` indicator over ``residues``.

    ``"!P"`` means the 20 standard amino acids except proline. The unknown
    column ``X`` is never selected.
    """
    if residues.startswith("!"):
        wanted = set(STANDARD_AA) - set(residues[1:])
    else:
        wanted = set(residues)
    unknown = wanted - set(STANDARD_AA)
    if unknown:
        raise ValueError(f"not amino acids: {sorted(unknown)}")
    return np.array([1.0 if a in wanted else 0.0 for a in alphabet],
                    dtype=np.float32)
