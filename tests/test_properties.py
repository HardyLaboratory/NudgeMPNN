"""The property vectors and the aggregates they are banded on."""

import numpy as np
import pytest

from nudgempnn.alphabet import RESTYPES
from nudgempnn.properties import (AGGREGATES, MASK_RULES,
                                  RUNNING_AGGREGATE_VECTORS, aggregate_value,
                                  aggregate_vector, apolar_vector,
                                  charge_vector, isoelectric_point,
                                  mask_vector, net_charge, oxidation_vector,
                                  property_vector, residue_counts,
                                  titration_charge)


def test_every_vector_is_20_wide_in_alphafold_order():
    for name in ("hydrophobicity", "charge", "oxidation"):
        v = property_vector(name)
        assert v.shape == (20,), name
        assert v.dtype == np.float32, name


def test_apolar_set_is_rosettas_plus_fwy():
    v = apolar_vector()
    for aa in "ACFGILMPVWY":
        assert v[RESTYPES.index(aa)] == 1.0, aa
    for aa in "DEHKNQRST":
        assert v[RESTYPES.index(aa)] == 0.0, aa
    assert v.sum() == 11.0


def test_charge_vector_at_ph_7_4():
    v = charge_vector(ph=7.4)
    assert v[RESTYPES.index("K")] == 1.0
    assert v[RESTYPES.index("R")] == 1.0
    assert v[RESTYPES.index("D")] == -1.0
    assert v[RESTYPES.index("E")] == -1.0
    # histidine is fractional, which is what makes a pH band meaningful
    # 1 / (1 + 10 ** (7.4 - 6.0)) = 0.0383 e
    assert v[RESTYPES.index("H")] == pytest.approx(0.0383, abs=1e-4)
    for aa in "AGSTNQCVLIMFWYP":
        assert v[RESTYPES.index(aa)] == 0.0, aa


def test_histidine_is_half_charged_at_its_pka():
    v = charge_vector(ph=6.0, his_pka=6.0)
    assert v[RESTYPES.index("H")] == pytest.approx(0.5, abs=1e-6)


def test_lowering_the_ph_protonates_histidine():
    low = charge_vector(ph=5.0)[RESTYPES.index("H")]
    high = charge_vector(ph=8.0)[RESTYPES.index("H")]
    assert low > 0.9
    assert high < 0.01


def test_oxidation_is_methionine_and_tryptophan_only():
    v = oxidation_vector()
    assert v.sum() == 2.0
    assert v[RESTYPES.index("M")] == 1.0
    assert v[RESTYPES.index("W")] == 1.0


def test_residue_counts_ignores_non_standard_residues():
    counts = residue_counts("AAAXKKZ")
    assert counts.sum() == 5.0
    assert counts[RESTYPES.index("A")] == 3.0
    assert counts[RESTYPES.index("K")] == 2.0


def test_net_charge_is_linear_in_composition():
    a = residue_counts("KKKDD")
    b = residue_counts("EEE")
    assert net_charge(a) == pytest.approx(1.0, abs=1e-5)
    assert net_charge(b) == pytest.approx(-3.0, abs=1e-5)
    assert net_charge(a + b) == pytest.approx(net_charge(a) + net_charge(b),
                                              abs=1e-5)


def test_net_charge_matches_the_running_band_vector():
    """The band tracks a dot product against this vector, so the two have to
    be the same thing or the band holds a different quantity from the one it
    names."""
    counts = residue_counts("KRDEHHGGSSMW")
    direct = net_charge(counts, ph=7.4)
    dotted = float(counts @ aggregate_vector("charge", ph=7.4))
    assert direct == pytest.approx(dotted, abs=1e-5)


def test_isoelectric_point_of_an_acidic_and_a_basic_sequence():
    acidic = residue_counts("DDDEEE")
    basic = residue_counts("KKKRRR")
    assert isoelectric_point(acidic) < 4.5
    assert isoelectric_point(basic) > 10.5


def test_isoelectric_point_is_where_the_charge_is_zero():
    counts = residue_counts("KRDEHGGSSYYCC")
    pi = isoelectric_point(counts)
    assert abs(titration_charge(counts, pi)) < 1e-3
    assert titration_charge(counts, pi - 1.0) > 0
    assert titration_charge(counts, pi + 1.0) < 0


def test_pi_is_not_linear_so_it_has_no_running_vector():
    assert "pi" in AGGREGATES
    assert "pi" not in RUNNING_AGGREGATE_VECTORS
    with pytest.raises(KeyError, match="not linear"):
        aggregate_vector("pi")


def test_unknown_names_raise_rather_than_defaulting():
    with pytest.raises(KeyError, match="unknown property"):
        property_vector("solubility")
    with pytest.raises(KeyError, match="unknown aggregate"):
        aggregate_value("hydropathy", np.zeros(20, np.float32))
    with pytest.raises(KeyError, match="unknown mask rule"):
        mask_vector("surface", {"exposure": np.zeros(1), "interface": np.zeros(1)})


@pytest.mark.parametrize("rule", sorted(MASK_RULES))
def test_every_mask_rule_is_in_zero_to_one(rule):
    rng = np.random.default_rng(0)
    weights = {"exposure": rng.uniform(size=25).astype(np.float32),
               "interface": rng.uniform(size=25).astype(np.float32)}
    m = mask_vector(rule, weights)
    assert m.shape == (25,)
    assert (m >= -1e-6).all() and (m <= 1.0 + 1e-6).all()


def test_exposed_non_interface_is_off_at_the_interface():
    """The mask the method was measured with. An exposed residue at the
    interface must not be penalised: that is where hydrophobicity is wanted."""
    weights = {"exposure": np.array([1.0, 1.0, 0.0], np.float32),
               "interface": np.array([0.0, 1.0, 0.0], np.float32)}
    m = mask_vector("exposed_non_interface", weights)
    np.testing.assert_allclose(m, [1.0, 0.0, 0.0], atol=1e-6)


def test_buried_is_the_complement_of_exposed():
    weights = {"exposure": np.array([0.0, 0.3, 1.0], np.float32),
               "interface": np.zeros(3, np.float32)}
    np.testing.assert_allclose(
        mask_vector("exposed", weights) + mask_vector("buried", weights),
        np.ones(3), atol=1e-6)
