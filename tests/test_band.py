"""The running-aggregate band. Runs on numpy."""

import numpy as np
import pytest

from nudgempnn.alphabet import MPNN_ALPHABET
from nudgempnn.band import band_logit_bias, build_band_arrays, running_aggregate
from nudgempnn.properties import charge_vector


def carry(seq):
    S = np.zeros((len(seq), 21), dtype=np.float32)
    for i, aa in enumerate(seq):
        if aa != "-":
            S[i, MPNN_ALPHABET.index(aa)] = 1.0
    return S


def charge_band(length, low=-2.0, high=2.0, weight=1.0, scale=5.0, mask=None):
    v = charge_vector(ph=7.4)
    return build_band_arrays([{
        "member": np.ones(length, np.float32),
        "mask": np.ones(length, np.float32) if mask is None else mask,
        "value": v,
        "direction": v,
        "low": low, "high": high, "scale": scale, "weight": weight,
    }])


def test_the_aggregate_is_the_sum_over_what_has_been_decoded():
    """Not the sum over what arrived. ProteinMPNN does not carry the incoming
    sequence forward, so a band read off it is calibrated on the wrong
    sequence."""
    band = charge_band(6)
    total, fraction = running_aggregate(carry("KK----"), band)
    assert float(total[0]) == pytest.approx(2.0, abs=1e-5)
    assert float(fraction[0]) == pytest.approx(2.0 / 6.0, abs=1e-6)

    total, fraction = running_aggregate(carry("KKDD--"), band)
    assert float(total[0]) == pytest.approx(0.0, abs=1e-5)
    assert float(fraction[0]) == pytest.approx(4.0 / 6.0, abs=1e-6)


def test_no_push_at_the_first_step():
    band = charge_band(10)
    out = np.asarray(band_logit_bias(carry("-" * 10), np.array([0]), band))
    assert np.abs(out).max() == pytest.approx(0.0)


def test_no_push_while_the_running_total_tracks_the_band():
    """The band is tested against itself scaled by the decoded fraction, so a
    chain sitting inside it is never pushed on."""
    band = charge_band(10, low=-2.0, high=2.0)
    out = np.asarray(band_logit_bias(carry("A" * 5 + "-" * 5),
                                     np.array([5]), band))
    assert np.abs(out).max() == pytest.approx(0.0)


def test_a_positive_excursion_discourages_positive_residues():
    """Four lysines in a ten-residue chain is +4 e against a band that allows
    +2 * 0.4 = +0.8 e at that point, so the push is to lower the charge."""
    band = charge_band(10, low=-2.0, high=2.0, weight=1.0, scale=5.0)
    out = np.asarray(band_logit_bias(carry("KKKK" + "-" * 6),
                                     np.array([4]), band))[0]
    assert out[MPNN_ALPHABET.index("K")] < 0
    assert out[MPNN_ALPHABET.index("R")] < 0
    assert out[MPNN_ALPHABET.index("D")] > 0
    assert out[MPNN_ALPHABET.index("E")] > 0
    assert out[MPNN_ALPHABET.index("A")] == pytest.approx(0.0)


def test_a_negative_excursion_pushes_the_other_way():
    band = charge_band(10, low=-2.0, high=2.0)
    out = np.asarray(band_logit_bias(carry("DDDDDD" + "-" * 4),
                                     np.array([6]), band))[0]
    assert out[MPNN_ALPHABET.index("K")] > 0
    assert out[MPNN_ALPHABET.index("D")] < 0


def test_the_push_grows_with_the_excursion():
    band = charge_band(12, low=-2.0, high=2.0)
    sizes = []
    for k in (3, 5, 7, 9):
        seq = "K" * k + "-" * (12 - k)
        out = np.asarray(band_logit_bias(carry(seq), np.array([k]), band))[0]
        sizes.append(abs(float(out[MPNN_ALPHABET.index("K")])))
    assert sizes == sorted(sizes)


def test_the_push_saturates_at_the_weight():
    """tanh means a run-away chain is pushed hard but never without limit, so
    the band cannot outvote an omitted residue at -1e6."""
    band = charge_band(40, low=-2.0, high=2.0, weight=3.0, scale=5.0)
    seq = "K" * 39 + "-"
    out = np.asarray(band_logit_bias(carry(seq), np.array([39]), band))[0]
    assert abs(float(out[MPNN_ALPHABET.index("K")])) < 3.0
    assert abs(float(out[MPNN_ALPHABET.index("K")])) > 2.9


def test_weight_scales_the_push():
    seq = "KKKK" + "-" * 6
    one = np.asarray(band_logit_bias(carry(seq), np.array([4]),
                                     charge_band(10, weight=1.0)))[0]
    three = np.asarray(band_logit_bias(carry(seq), np.array([4]),
                                       charge_band(10, weight=3.0)))[0]
    np.testing.assert_allclose(three, 3.0 * one, atol=1e-5)


def test_the_mask_decides_where_the_push_lands():
    mask = np.zeros(10, np.float32)
    mask[5:] = 1.0
    band = charge_band(10, mask=mask)
    seq = "KKKK" + "-" * 6
    off = np.asarray(band_logit_bias(carry(seq), np.array([4]), band))
    on = np.asarray(band_logit_bias(carry(seq), np.array([7]), band))
    assert np.abs(off).max() == pytest.approx(0.0)
    assert np.abs(on).max() > 0.0


def test_arrays_are_in_proteinmpnn_order():
    """The kernel runs after ColabDesign has converted its inputs, so the
    vectors have to be permuted on the way in."""
    band = charge_band(4)
    assert band["value"].shape == (1, 21)
    assert band["value"][0, MPNN_ALPHABET.index("K")] == pytest.approx(1.0)
    assert band["value"][0, MPNN_ALPHABET.index("D")] == pytest.approx(-1.0)
    assert band["value"][0, MPNN_ALPHABET.index("X")] == pytest.approx(0.0)


def test_zero_weight_builds_nothing_so_the_sampler_stays_stock():
    assert charge_band(5, weight=0.0) is None
    assert build_band_arrays([]) is None


def test_bad_bands_are_refused():
    v = charge_vector()
    base = {"member": np.ones(5, np.float32), "mask": np.ones(5, np.float32),
            "value": v, "direction": v, "low": -2.0, "high": 2.0,
            "scale": 5.0, "weight": 1.0}
    with pytest.raises(ValueError, match="scale must be positive"):
        build_band_arrays([{**base, "scale": 0.0}])
    with pytest.raises(ValueError, match="inverted target"):
        build_band_arrays([{**base, "low": 3.0, "high": -3.0}])
    with pytest.raises(ValueError, match="no positions to measure"):
        build_band_arrays([{**base, "member": np.zeros(5, np.float32)}])
    with pytest.raises(ValueError, match="disagree about the chain length"):
        build_band_arrays([base, {**base, "member": np.ones(7, np.float32),
                                  "mask": np.ones(7, np.float32)}])
