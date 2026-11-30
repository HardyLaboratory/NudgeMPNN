"""The first test in the suite: the alphabet permutation.

This is the one error in this package that nothing downstream can detect. Hand
a bias matrix to the wrong residue order and it still runs, still has a
plausible shape, and biases the wrong residues. So the permutation is pinned
here as a literal: change either alphabet string and this fails loudly instead
of a design campaign quietly optimising the wrong thing.
"""

import numpy as np
import pytest

from nudgempnn.alphabet import (AF_ALPHABET, AF_TO_MPNN, MPNN_ALPHABET,
                                MPNN_TO_AF, RESTYPES, af_to_mpnn, mpnn_to_af,
                                residue_indicator)

# Official ProteinMPNN, protein_mpnn_utils.py, and the same string in
# ColabDesign at colabdesign/mpnn/model.py:313.
EXPECTED_MPNN = "ACDEFGHIKLMNPQRSTVWYX"

# ColabDesign / AlphaFold, colabdesign/mpnn/model.py:314.
EXPECTED_AF = "ARNDCQEGHILKMFPSTWYVX"

#: ``AF_TO_MPNN[j]`` is where in AlphaFold order to read the residue
#: ProteinMPNN holds at index ``j``.
EXPECTED_AF_TO_MPNN = (0, 4, 3, 6, 13, 7, 8, 9, 11, 10, 12, 2, 14, 5, 1, 15,
                       16, 19, 17, 18, 20)

EXPECTED_MPNN_TO_AF = (0, 14, 11, 2, 1, 13, 3, 5, 6, 7, 9, 8, 10, 4, 12, 15,
                       16, 18, 19, 17, 20)


def test_alphabets_are_the_strings_the_two_codebases_use():
    assert MPNN_ALPHABET == EXPECTED_MPNN
    assert AF_ALPHABET == EXPECTED_AF
    assert len(MPNN_ALPHABET) == len(AF_ALPHABET) == 21
    assert set(MPNN_ALPHABET) == set(AF_ALPHABET)
    assert RESTYPES == list(EXPECTED_AF[:20])


def test_permutation_is_pinned():
    assert AF_TO_MPNN == EXPECTED_AF_TO_MPNN
    assert MPNN_TO_AF == EXPECTED_MPNN_TO_AF


def test_permutation_is_self_consistent():
    for j, a in enumerate(MPNN_ALPHABET):
        assert AF_ALPHABET[AF_TO_MPNN[j]] == a
    for j, a in enumerate(AF_ALPHABET):
        assert MPNN_ALPHABET[MPNN_TO_AF[j]] == a


@pytest.mark.parametrize("residue", list("ACDEFGHIKLMNPQRSTVWY"))
def test_a_single_residue_lands_on_that_residue(residue):
    """A bias on one residue has to come out on the same residue."""
    vector = np.zeros(20, dtype=np.float32)
    vector[RESTYPES.index(residue)] = 1.0
    out = af_to_mpnn(vector)
    assert out.shape == (21,)
    assert out[MPNN_ALPHABET.index(residue)] == 1.0
    assert out.sum() == 1.0


def test_tryptophan_moves_from_17_to_18():
    """The concrete case, written out, so the direction is unambiguous."""
    assert AF_ALPHABET.index("W") == 17
    assert MPNN_ALPHABET.index("W") == 18
    vector = np.zeros(20, dtype=np.float32)
    vector[17] = -3.0                      # tryptophan, in AlphaFold order
    out = af_to_mpnn(vector)
    assert out[18] == -3.0                 # tryptophan, in ProteinMPNN order
    assert out[17] == 0.0                  # valine is untouched


def test_the_naive_identity_mapping_hits_the_wrong_residue():
    """What the permutation exists to prevent, asserted rather than described.

    Index 1 is arginine in AlphaFold order and cysteine in ProteinMPNN order.
    A matrix passed through without the permutation moves a penalty meant for
    arginine onto cysteine, and nothing downstream can tell.
    """
    assert AF_ALPHABET[1] == "R"
    assert MPNN_ALPHABET[1] == "C"

    vector = np.zeros(20, dtype=np.float32)
    vector[RESTYPES.index("R")] = -5.0

    correct = af_to_mpnn(vector)
    naive = np.concatenate([vector, np.zeros(1, np.float32)])

    assert correct[MPNN_ALPHABET.index("R")] == -5.0
    assert correct[MPNN_ALPHABET.index("C")] == 0.0
    # the naive version puts the arginine penalty on cysteine
    assert naive[MPNN_ALPHABET.index("C")] == -5.0
    assert naive[MPNN_ALPHABET.index("R")] == 0.0
    assert not np.allclose(correct, naive)


def test_unknown_column_is_zero_and_never_biased():
    vector = np.full(20, -1.0, dtype=np.float32)
    out = af_to_mpnn(vector)
    assert out[MPNN_ALPHABET.index("X")] == 0.0
    assert (out[:20] == -1.0).all() or out.shape == (21,)
    assert np.count_nonzero(out) == 20


def test_round_trip_is_the_identity():
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(7, 20)).astype(np.float32)
    there = af_to_mpnn(matrix)
    assert there.shape == (7, 21)
    back = mpnn_to_af(there)
    np.testing.assert_allclose(back[:, :20], matrix, atol=0)
    assert (back[:, 20] == 0).all()


def test_works_on_a_matrix_row_by_row():
    """The matrix path and the vector path must agree."""
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(5, 20)).astype(np.float32)
    whole = af_to_mpnn(matrix)
    for i in range(matrix.shape[0]):
        np.testing.assert_allclose(whole[i], af_to_mpnn(matrix[i]), atol=0)


def test_a_21_wide_input_is_permuted_not_padded():
    vector = np.arange(21, dtype=np.float32)
    out = af_to_mpnn(vector)
    for j, a in enumerate(MPNN_ALPHABET):
        assert out[j] == AF_ALPHABET.index(a)


def test_bad_width_raises():
    with pytest.raises(ValueError, match="20 or 21"):
        af_to_mpnn(np.zeros(19, dtype=np.float32))


@pytest.mark.parametrize("bad", [
    "ACDEFGHIKLMNPQRSTVWY",      # 20 wide, no X column
    "ACDEFGHIKLMNPQRSTVWYZ",     # Z is not a column
    "AACDEFGHIKLMNPQRSTVWY",     # A twice, Y dropped
])
def test_a_garbled_alphabet_is_refused(bad):
    """The order a caller states is the one thing here that can be checked."""
    with pytest.raises(ValueError, match="permutation"):
        af_to_mpnn(np.zeros(20, dtype=np.float32), bad)
    with pytest.raises(ValueError, match="permutation"):
        mpnn_to_af(np.zeros(21, dtype=np.float32), bad)


def test_residue_indicator_is_in_the_alphabet_given():
    ind = residue_indicator("GST", MPNN_ALPHABET)
    assert ind.shape == (21,)
    for aa in "GST":
        assert ind[MPNN_ALPHABET.index(aa)] == 1.0
    assert ind.sum() == 3.0

    af = residue_indicator("GST", AF_ALPHABET)
    for aa in "GST":
        assert af[AF_ALPHABET.index(aa)] == 1.0
    # the same residues, different columns -- which is the whole point
    assert not np.allclose(ind, af)


def test_negated_indicator_excludes_only_that_residue():
    ind = residue_indicator("!P", MPNN_ALPHABET)
    assert ind.sum() == 19.0
    assert ind[MPNN_ALPHABET.index("P")] == 0.0
    assert ind[MPNN_ALPHABET.index("X")] == 0.0


def test_indicator_rejects_a_non_residue():
    with pytest.raises(ValueError, match="not amino acids"):
        residue_indicator("BZ")
