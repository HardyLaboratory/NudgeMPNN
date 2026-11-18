"""The ESM-2 term: the parts that are arithmetic, and the parts that are wiring.

Nothing here runs ESM-2. The forward pass is a copy of a port that was verified
against the reference implementation in the engine this package was extracted
from, and re-verifying it needs 2.6 GB of weights. What is tested here is what
the move could plausibly have broken: the vocabulary permutation, the centring
and floor, and whether asking for the term through the public entry points
produces the axis the sampler expects -- or a clear refusal.

The one test that does need weights is skipped unless ``$NUDGEMPNN_ESM2_DIR``
points at a conversion.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from nudgempnn import (EXPORTABLE_TERMS, MEASURED_WEIGHTS, PROFILE_TERMS,
                       STATIC_TERMS, TERMS, axes_for_terms, build_bias_matrix,
                       describe, term_axis)
from nudgempnn.alphabet import RESTYPES
from nudgempnn.esm import LOGP_FLOOR, centre, esm_axis, onehot


# --- the term's place in the table ------------------------------------------

def test_esm_is_a_known_term_but_carries_no_measured_weight():
    """It was not in the 624-backbone screen, so a default would be a fiction."""
    assert "esm" in TERMS
    assert "esm" in PROFILE_TERMS
    assert "esm" not in MEASURED_WEIGHTS


def test_esm_exports_like_a_static_term():
    """The profile is fixed before decoding, so it belongs in a bias file."""
    assert "esm" in EXPORTABLE_TERMS
    assert set(STATIC_TERMS) < set(EXPORTABLE_TERMS)


def test_term_axis_refuses_esm_and_says_where_to_go():
    with pytest.raises(ValueError, match="esm_axis|esm_sequence"):
        term_axis("esm")


# --- the vocabulary permutation ---------------------------------------------

def test_aa20_to_esm_matrix_is_a_permutation_of_one_hots():
    """Each amino acid maps to exactly one ESM-2 token, and no token twice.

    The analogue of ``test_alphabet.py`` for the other alphabet in the package.
    A wrong row here silently scores the wrong residue, exactly as a wrong
    ProteinMPNN/AlphaFold permutation silently biases the wrong one.
    """
    from nudgempnn.esm import aa20_to_esm_matrix

    mat = aa20_to_esm_matrix()
    assert mat.shape[0] == len(RESTYPES) == 20
    assert set(np.unique(mat)) <= {0.0, 1.0}
    assert (mat.sum(axis=1) == 1).all()           # one token per amino acid
    assert mat.sum(axis=0).max() == 1             # no token used twice


# --- centring and the floor -------------------------------------------------

def test_centre_removes_the_per_position_mean():
    logp = np.log(np.full((4, 20), 1.0 / 20, dtype=np.float32))
    assert np.allclose(centre(logp), 0.0, atol=1e-6)


def test_centre_is_per_position_not_global():
    logp = np.zeros((2, 20), dtype=np.float32)
    logp[0] = np.arange(20)
    logp[1] = np.arange(20) + 100.0
    out = centre(logp, floor=-1e9)
    assert np.allclose(out[0], out[1])


def test_centre_floors_the_very_unlikely():
    """ESM-2 reaches about -20; at weight 3 that would outvote every axis."""
    logp = np.zeros((1, 20), dtype=np.float32)
    logp[0, 0] = -40.0
    assert centre(logp)[0, 0] == pytest.approx(LOGP_FLOOR)


def test_centre_floors_after_centring_not_before():
    """A per-position constant must not change which entries get clipped."""
    logp = np.linspace(-12, -1, 20, dtype=np.float32)[None]
    shifted = logp + 7.0
    assert np.allclose(centre(logp), centre(shifted))


# --- the strict one-hot -----------------------------------------------------

def test_onehot_is_in_alphafold_order():
    out = onehot("AR")
    assert out[0, RESTYPES.index("A")] == 1.0
    assert out[1, RESTYPES.index("R")] == 1.0
    assert out.sum() == 2.0


def test_onehot_refuses_a_non_standard_residue():
    """structure.one_hot zeroes it; here that would be a token ESM-2 cannot read."""
    with pytest.raises(ValueError, match="not one of the 20"):
        onehot("AXR")


# --- the axis ---------------------------------------------------------------

def test_esm_axis_at_weight_zero_is_inert_and_runs_no_model():
    """No weights, no jax, no sequence: still a well-formed axis."""
    axis = esm_axis("ACDEF", weight=0.0)
    assert axis.weight == 0.0
    assert axis.mode == "profile"
    assert axis.name == "esm"


def test_esm_axis_without_a_sequence_is_inert():
    assert esm_axis(None, weight=2.0).weight == 0.0


def test_esm_axis_accepts_a_precomputed_profile():
    """Reusing one profile across samples of a backbone must not need the model."""
    profile = np.zeros((7, 20), dtype=np.float32)
    profile[:, 3] = 1.5
    axis = esm_axis(None, weight=2.0, profile=profile)
    assert axis.weight == 2.0
    assert axis.profile.shape == (7, 20)


def test_a_profile_axis_adds_its_profile_to_the_matrix():
    """Sign convention: a profile states what is wanted, so it adds positively."""
    L = 5
    profile = np.zeros((L, 20), dtype=np.float32)
    profile[:, 2] = 1.0
    axis = esm_axis(None, weight=3.0, mask="all", profile=profile)
    weights = {"exposure": np.ones(L, np.float32),
               "interface": np.zeros(L, np.float32)}

    bias = build_bias_matrix([axis], weights)

    assert bias[:, 2] == pytest.approx(3.0)
    assert bias[:, 1] == pytest.approx(0.0)


def test_the_profile_must_match_the_backbone_length():
    axis = esm_axis(None, weight=1.0, mask="all",
                    profile=np.zeros((4, 20), dtype=np.float32))
    weights = {"exposure": np.ones(9, np.float32),
               "interface": np.zeros(9, np.float32)}
    with pytest.raises(ValueError, match=r"expected \(9, 20\)"):
        build_bias_matrix([axis], weights)


def test_describe_names_the_esm_axis():
    axis = esm_axis(None, weight=1.5, profile=np.zeros((3, 20), np.float32))
    assert "esm(w=1.5" in describe([axis])


# --- the public entry point -------------------------------------------------

def test_axes_for_terms_demands_an_explicit_esm_weight():
    with pytest.raises(ValueError, match="no measured weight"):
        axes_for_terms(["hyd", "esm"])


def test_axes_for_terms_demands_a_sequence_for_a_weighted_esm():
    with pytest.raises(ValueError, match="needs esm_sequence"):
        axes_for_terms(["esm"], weights={"esm": 1.0})


def test_axes_for_terms_at_esm_weight_zero_needs_no_sequence():
    axes = axes_for_terms(["esm"], weights={"esm": 0.0})
    assert [a.weight for a in axes] == [0.0]


def test_axes_for_terms_takes_a_precomputed_esm_profile():
    axes = axes_for_terms(
        ["hyd", "esm"], weights={"hyd": 3.0, "esm": 1.0},
        esm_kwargs={"profile": np.zeros((6, 20), dtype=np.float32)})
    assert [a.name for a in axes] == ["hyd", "esm"]


def test_axes_for_terms_survives_a_generator_of_terms():
    """``terms`` is iterated twice now; a generator must not empty in between."""
    axes = axes_for_terms((t for t in ["hyd", "esm"]),
                          weights={"hyd": 3.0, "esm": 0.0})
    assert [a.name for a in axes] == ["hyd", "esm"]


def test_mot_is_still_skipped_and_esm_still_appended():
    axes = axes_for_terms(["hyd", "mot", "esm"],
                          weights={"hyd": 3.0, "mot": 2.0, "esm": 0.0})
    assert [a.name for a in axes] == ["hyd", "esm"]


# --- the one test that needs the weights ------------------------------------

@pytest.mark.skipif(not os.environ.get("NUDGEMPNN_ESM2_DIR"),
                    reason="set NUDGEMPNN_ESM2_DIR to a converted ESM-2 to run")
def test_a_real_profile_is_centred_floored_and_the_right_shape():
    pytest.importorskip("jax")
    from nudgempnn.esm import esm_profile

    seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
    profile = esm_profile(seq, mode="unmasked")

    assert profile.shape == (len(seq), 20)
    assert profile.min() >= LOGP_FLOOR
    assert profile.max() > 0            # centring puts the likely above zero
