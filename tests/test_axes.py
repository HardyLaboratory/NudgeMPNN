"""Axes, and the static matrix built from them."""

import numpy as np
import pytest

from nudgempnn.alphabet import RESTYPES
from nudgempnn.axes import (MEASURED_CHARGE_BAND, MEASURED_WEIGHTS, PROFILE_TERMS,
                            SAMPLER_TERMS, STATIC_TERMS, BiasAxis,
                            axes_for_terms, build_bias_matrix, describe,
                            is_running_band, term_axis)
from nudgempnn.structure import one_hot


def weights(exposure, interface=None):
    exposure = np.asarray(exposure, dtype=np.float32)
    if interface is None:
        interface = np.zeros_like(exposure)
    return {"exposure": exposure,
            "interface": np.asarray(interface, dtype=np.float32),
            "burial": np.zeros_like(exposure)}


def test_measured_weights_are_the_validated_ones():
    """The weights each term was validated at, against the same shared control
    decode of the same 624 backbones."""
    assert MEASURED_WEIGHTS == {"hyd": 3.0, "ox": 3.0, "chg": 1.0, "mot": 2.0,
                                "esm": 0.3}
    assert MEASURED_CHARGE_BAND == (-2.0, 2.0)


def test_the_tiers_partition_the_terms():
    assert (set(STATIC_TERMS) | set(SAMPLER_TERMS) | set(PROFILE_TERMS)
            == set(MEASURED_WEIGHTS))
    assert not set(STATIC_TERMS) & set(SAMPLER_TERMS)


def test_zero_weight_gives_an_exactly_zero_matrix():
    """An all-zero configuration has to leave sampling bit-for-bit unchanged,
    so the matrix must be exactly zero, not nearly zero."""
    axes = [term_axis("hyd", 0.0), term_axis("ox", 0.0)]
    m = build_bias_matrix(axes, weights(np.ones(10)))
    assert m.shape == (10, 20)
    assert not m.any()


def test_penalise_discourages_the_property_where_the_mask_is_on():
    axis = term_axis("hyd", 3.0)
    m = build_bias_matrix([axis], weights([1.0, 0.0]))
    # row 0 is exposed, so apolar residues are discouraged
    assert m[0, RESTYPES.index("L")] == pytest.approx(-3.0)
    assert m[0, RESTYPES.index("K")] == pytest.approx(0.0)
    # row 1 is buried, so nothing is pushed
    assert not m[1].any()


def test_penalise_scales_linearly_with_weight_and_mask():
    one = build_bias_matrix([term_axis("hyd", 1.0)], weights([1.0, 0.5]))
    three = build_bias_matrix([term_axis("hyd", 3.0)], weights([1.0, 0.5]))
    np.testing.assert_allclose(three, 3.0 * one, atol=1e-6)
    assert one[1, RESTYPES.index("L")] == pytest.approx(-0.5)


def test_oxidation_hits_only_methionine_and_tryptophan():
    m = build_bias_matrix([term_axis("ox", 3.0)], weights([1.0]))
    negative = [RESTYPES[i] for i in range(20) if m[0, i] < 0]
    assert sorted(negative) == ["M", "W"]


def test_the_interface_is_spared_by_the_measured_mask():
    """Whether the interface was excluded was the difference between a
    developability nudge and a term that stripped 12.8 points of interface
    hydrophobicity."""
    m = build_bias_matrix([term_axis("hyd", 3.0)],
                          weights([1.0, 1.0], interface=[0.0, 1.0]))
    assert m[0, RESTYPES.index("L")] < -2.9
    assert m[1, RESTYPES.index("L")] == pytest.approx(0.0)


def test_two_axes_add():
    both = build_bias_matrix([term_axis("hyd", 3.0), term_axis("ox", 3.0)],
                             weights([1.0]))
    hyd = build_bias_matrix([term_axis("hyd", 3.0)], weights([1.0]))
    ox = build_bias_matrix([term_axis("ox", 3.0)], weights([1.0]))
    np.testing.assert_allclose(both, hyd + ox, atol=1e-6)
    # methionine is apolar and oxidisable, so it takes both
    assert both[0, RESTYPES.index("M")] < both[0, RESTYPES.index("L")]


def test_a_running_band_is_refused_by_the_static_matrix():
    """The honest failure: it is measured on the sequence being decoded, so it
    has no entry in a matrix fixed before decoding starts."""
    axis = term_axis("chg", 1.0)
    assert is_running_band(axis)
    with pytest.raises(ValueError, match="sequence being decoded"):
        build_bias_matrix([axis], weights(np.ones(5)), one_hot("AAAAA"))


def test_a_zero_weight_running_band_is_simply_ignored():
    axis = term_axis("chg", 0.0)
    m = build_bias_matrix([axis], weights(np.ones(4)), one_hot("AAAA"))
    assert not m.any()


def test_axes_for_terms_drops_the_motif_term():
    axes = axes_for_terms(["hyd", "ox", "mot"])
    assert [a.name for a in axes] == ["hyd", "ox"]
    with pytest.raises(ValueError, match="decode-time kernel"):
        term_axis("mot")


def test_repel_band_pushes_out_through_the_chosen_edge():
    """The isoelectric point, pushed away from the formulation pH. Measured on
    the incoming sequence, because pI has no partial sum to track."""
    sequence = "KRDEHHGGSSYY"
    inside = BiasAxis(property="charge", weight=1.0, mask="all",
                      mode="repel_band", aggregate="pi",
                      target=(0.0, 14.0), scale=1.0, prefer="low")
    m = build_bias_matrix([inside], weights(np.ones(len(sequence))),
                          one_hot(sequence))
    # pushed down and out, so positive residues are discouraged
    assert m[0, RESTYPES.index("K")] < 0
    assert m[0, RESTYPES.index("D")] > 0


def test_repel_band_is_inert_when_already_outside():
    sequence = "DDDDEEEE"
    axis = BiasAxis(property="charge", weight=1.0, mask="all",
                    mode="repel_band", aggregate="pi",
                    target=(6.4, 8.4), scale=1.0, prefer="low")
    m = build_bias_matrix([axis], weights(np.ones(len(sequence))),
                          one_hot(sequence))
    assert not m.any()


def test_profile_mode_states_what_is_wanted_so_its_sign_is_positive():
    profile = np.zeros((3, 20), dtype=np.float32)
    profile[:, RESTYPES.index("E")] = 1.0
    axis = BiasAxis(weight=2.0, mask="all", mode="profile", profile=profile,
                    label="prof")
    m = build_bias_matrix([axis], weights(np.ones(3)))
    assert m[0, RESTYPES.index("E")] == pytest.approx(2.0)


def test_profile_shape_is_checked():
    axis = BiasAxis(weight=1.0, mask="all", mode="profile",
                    profile=np.zeros((2, 20), np.float32))
    with pytest.raises(ValueError, match="expected"):
        build_bias_matrix([axis], weights(np.ones(5)))


def test_band_without_a_reference_sequence_raises():
    axis = BiasAxis(property="charge", weight=1.0, mode="repel_band",
                    aggregate="pi", target=(6.0, 8.0))
    with pytest.raises(ValueError, match="reference_onehot"):
        build_bias_matrix([axis], weights(np.ones(3)))


def test_bad_axes_are_refused_at_construction():
    with pytest.raises(ValueError, match="unknown mode"):
        BiasAxis(property="charge", mode="nudge")
    with pytest.raises(ValueError, match="needs a target"):
        BiasAxis(property="charge", mode="band")
    with pytest.raises(ValueError, match="inverted target"):
        BiasAxis(property="charge", mode="band", target=(2.0, -2.0))
    with pytest.raises(ValueError, match="needs a property"):
        BiasAxis(mode="penalise")
    with pytest.raises(KeyError, match="unknown property"):
        BiasAxis(property="stickiness")
    with pytest.raises(KeyError, match="unknown mask rule"):
        BiasAxis(property="charge", mask="outside")


def test_describe_names_only_what_is_on():
    axes = [term_axis("hyd", 3.0), term_axis("ox", 0.0)]
    text = describe(axes, {"deamidation": 2.0, "isomerisation": 0.0})
    assert "hyd(w=3" in text
    assert "ox" not in text
    assert "motif:deamidation(w=2)" in text
    assert "isomerisation" not in text
    assert describe([], {}) == "none"
