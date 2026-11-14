"""The context-aware kernel. Runs on numpy, so no GPU and no JAX needed."""

import numpy as np
import pytest

from nudgempnn.alphabet import MPNN_ALPHABET
from nudgempnn.motifs import (LIABILITY_MOTIFS, MEASURED_MOTIF_WEIGHT, Motif,
                              MotifMember, build_motif_arrays, count_motifs,
                              measured_motif_weights, motif_logit_bias,
                              motif_names, resolve_motifs)


def carry(seq):
    """``[L, 21]`` partial one-hot. ``-`` is a position not yet decoded."""
    S = np.zeros((len(seq), 21), dtype=np.float32)
    for i, aa in enumerate(seq):
        if aa != "-":
            S[i, MPNN_ALPHABET.index(aa)] = 1.0
    return S


def bias_at(seq, position, weights, chain_idx=None):
    """The logit bias for ``position``, given the partial sequence ``seq``."""
    arrays = build_motif_arrays(resolve_motifs(weights))
    if chain_idx is None:
        chain_idx = np.zeros(len(seq), dtype=np.int32)
    out = motif_logit_bias(carry(seq), np.array([position]), arrays,
                           np.asarray(chain_idx))
    return np.asarray(out)[0]


def penalty_on(seq, position, residue, weights, chain_idx=None):
    return float(bias_at(seq, position, weights,
                         chain_idx)[MPNN_ALPHABET.index(residue)])


DEAM = {"deamidation": 2.0}
GLYC = {"glycosylation": 2.0}


def test_the_three_classes_are_the_documented_patterns():
    assert motif_names() == ("deamidation", "isomerisation", "glycosylation")
    assert LIABILITY_MOTIFS["deamidation"].members[0].residues == "N"
    assert LIABILITY_MOTIFS["deamidation"].members[1].residues == "GST"
    assert LIABILITY_MOTIFS["isomerisation"].members[1].residues == "GP"
    assert LIABILITY_MOTIFS["glycosylation"].members[1].residues == "!P"
    assert MEASURED_MOTIF_WEIGHT == 2.0
    assert measured_motif_weights() == {"deamidation": 2.0,
                                        "isomerisation": 2.0,
                                        "glycosylation": 2.0}


def test_second_member_is_penalised_when_the_first_landed_first():
    """N is already there, so placing G next to it completes NG."""
    assert penalty_on("N-", 1, "G", DEAM) == pytest.approx(-2.0)
    assert penalty_on("N-", 1, "S", DEAM) == pytest.approx(-2.0)
    assert penalty_on("N-", 1, "T", DEAM) == pytest.approx(-2.0)
    # anything that does not complete the motif is untouched
    assert penalty_on("N-", 1, "A", DEAM) == pytest.approx(0.0)


def test_first_member_is_penalised_when_the_second_landed_first():
    """The decoding order is random, so the member decoded LAST is the one
    penalised. Here G arrived first, so N is penalised."""
    assert penalty_on("-G", 0, "N", DEAM) == pytest.approx(-2.0)
    assert penalty_on("-G", 0, "A", DEAM) == pytest.approx(0.0)


def test_nothing_is_penalised_when_the_partner_is_absent():
    assert penalty_on("A-", 1, "G", DEAM) == pytest.approx(0.0)
    assert penalty_on("--", 1, "G", DEAM) == pytest.approx(0.0)


def test_exactly_one_member_of_a_completed_motif_is_penalised():
    """Whatever the order, the penalty is applied once, not twice."""
    weight = float(bias_at("N-", 1, DEAM).min())
    assert weight == pytest.approx(-2.0)
    assert float(bias_at("-G", 0, DEAM).min()) == pytest.approx(-2.0)


def test_a_motif_does_not_reach_across_a_chain_boundary():
    """A liability motif is a property of one polypeptide. A pattern read over
    a target/binder junction is not one."""
    chains = np.array([0, 1], dtype=np.int32)
    assert penalty_on("N-", 1, "G", DEAM, chain_idx=chains) == pytest.approx(0.0)
    # same residues, same chain, and it fires
    same = np.array([0, 0], dtype=np.int32)
    assert penalty_on("N-", 1, "G", DEAM, chain_idx=same) == pytest.approx(-2.0)


def test_a_motif_does_not_run_off_the_end_of_the_sequence():
    assert penalty_on("--N", 2, "N", DEAM) == pytest.approx(0.0)


def test_the_sequon_fires_on_its_two_real_members_alone():
    """The guard X is optimistic, so an undecoded middle does not block it."""
    assert penalty_on("N--", 2, "T", GLYC) == pytest.approx(-2.0)
    assert penalty_on("--T", 0, "N", GLYC) == pytest.approx(-2.0)


def test_the_sequon_is_cancelled_by_a_decoded_proline():
    assert penalty_on("NP-", 2, "T", GLYC) == pytest.approx(0.0)
    assert penalty_on("NA-", 2, "T", GLYC) == pytest.approx(-2.0)


def test_the_guard_position_is_never_itself_penalised():
    """Penalising 19 of 20 amino acids at a position forces the twentieth."""
    row = bias_at("N-T", 1, GLYC)
    assert float(np.abs(row).max()) == pytest.approx(0.0)


def test_weights_add_across_classes():
    both = {"deamidation": 2.0, "isomerisation": 3.0}
    # DG completes isomerisation only
    assert penalty_on("D-", 1, "G", both) == pytest.approx(-3.0)
    # NG completes deamidation only
    assert penalty_on("N-", 1, "G", both) == pytest.approx(-2.0)


def test_weight_scales_the_penalty():
    assert penalty_on("N-", 1, "G", {"deamidation": 5.0}) == pytest.approx(-5.0)


def test_zero_weight_builds_nothing_so_the_sampler_stays_stock():
    assert build_motif_arrays(resolve_motifs({"deamidation": 0.0})) is None
    assert build_motif_arrays(()) is None


def test_array_shapes_are_padded_to_the_widest_motif():
    arrays = build_motif_arrays(resolve_motifs(measured_motif_weights()))
    assert arrays["offset"].shape == (3, 3)
    assert arrays["allowed"].shape == (3, 3, 21)
    assert arrays["weight"].shape == (3,)
    # the two-member motifs have a padded third slot, marked inactive
    assert arrays["active"].sum() == 2 + 2 + 3


def test_padding_does_not_veto_a_real_motif():
    """With the two-member and three-member motifs packed together, the padded
    slot must stay neutral."""
    weights = measured_motif_weights()
    assert penalty_on("N-", 1, "G", weights) == pytest.approx(-2.0)
    assert penalty_on("D-", 1, "P", weights) == pytest.approx(-2.0)


def test_unknown_motif_raises():
    with pytest.raises(KeyError, match="unknown motif"):
        resolve_motifs({"oxidation": 1.0})


def test_a_motif_needs_two_members_and_a_penalisable_one():
    with pytest.raises(ValueError, match="at least two members"):
        build_motif_arrays([Motif("solo", (MotifMember(0, "N"),), 1.0)])
    with pytest.raises(ValueError, match="no penalisable member"):
        build_motif_arrays([Motif(
            "guarded",
            (MotifMember(0, "N", penalise=False),
             MotifMember(1, "G", penalise=False)),
            1.0)])


def test_count_motifs_on_known_sequences():
    assert count_motifs("ANGA")["deamidation"] == 1
    assert count_motifs("NGNSNT")["deamidation"] == 3
    assert count_motifs("ADGA")["isomerisation"] == 1
    assert count_motifs("ADPA")["isomerisation"] == 1
    assert count_motifs("NAT")["glycosylation"] == 1
    assert count_motifs("NPT")["glycosylation"] == 0
    assert count_motifs("AAAA") == {"deamidation": 0, "isomerisation": 0,
                                    "glycosylation": 0}


def test_count_motifs_does_not_run_off_the_end():
    assert count_motifs("AAN")["deamidation"] == 0
    assert count_motifs("AN")["glycosylation"] == 0
