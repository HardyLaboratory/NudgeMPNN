"""The ESM-2 term: the vocabulary permutation, the arithmetic and the wiring.

Nothing here runs ESM-2; ``tests/cross_env_check.py`` does that.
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

def test_esm_is_a_known_term_with_a_measured_weight():
    assert "esm" in TERMS
    assert "esm" in PROFILE_TERMS
    assert MEASURED_WEIGHTS["esm"] == 0.3


def test_esm_exports_like_a_static_term():
    assert "esm" in EXPORTABLE_TERMS
    assert set(STATIC_TERMS) < set(EXPORTABLE_TERMS)


def test_term_axis_refuses_esm_and_says_where_to_go():
    with pytest.raises(ValueError, match="esm_axis|esm_sequence"):
        term_axis("esm")


# --- the vocabulary permutation ---------------------------------------------

def test_aa20_to_esm_matrix_is_a_permutation_of_one_hots():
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
    logp = np.zeros((1, 20), dtype=np.float32)
    logp[0, 0] = -40.0
    assert centre(logp)[0, 0] == pytest.approx(LOGP_FLOOR)


def test_centre_floors_after_centring_not_before():
    logp = np.linspace(-12, -1, 20, dtype=np.float32)[None]
    assert np.allclose(centre(logp), centre(logp + 7.0))


# --- the strict one-hot -----------------------------------------------------

def test_onehot_is_in_alphafold_order():
    out = onehot("AR")
    assert out[0, RESTYPES.index("A")] == 1.0
    assert out[1, RESTYPES.index("R")] == 1.0
    assert out.sum() == 2.0


def test_onehot_refuses_a_non_standard_residue():
    with pytest.raises(ValueError, match="not one of the 20"):
        onehot("AXR")


# --- the axis ---------------------------------------------------------------

def test_esm_axis_at_weight_zero_is_inert_and_runs_no_model():
    axis = esm_axis("ACDEF", weight=0.0)
    assert axis.weight == 0.0
    assert axis.mode == "profile"
    assert axis.name == "esm"


def test_esm_axis_without_a_sequence_is_inert():
    assert esm_axis(None, weight=2.0).weight == 0.0


def test_esm_axis_accepts_a_precomputed_profile():
    profile = np.zeros((7, 20), dtype=np.float32)
    profile[:, 3] = 1.5
    axis = esm_axis(None, weight=2.0, profile=profile)
    assert axis.weight == 2.0
    assert axis.profile.shape == (7, 20)


def test_a_profile_axis_adds_its_profile_to_the_matrix():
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

def test_axes_for_terms_uses_the_measured_esm_weight_unless_overridden():
    profile = np.zeros((3, 20), np.float32)
    axes = axes_for_terms(["esm"], esm_kwargs={"profile": profile})
    assert axes[0].weight == 0.3
    explicit = axes_for_terms(["esm"], weights={"esm": 1.0},
                              esm_kwargs={"profile": profile})
    assert explicit[0].weight == 1.0


def test_axes_for_terms_demands_a_sequence_for_a_weighted_esm():
    with pytest.raises(ValueError, match="needs esm_sequence"):
        axes_for_terms(["esm"], weights={"esm": 1.0})
    with pytest.raises(ValueError, match="needs esm_sequence"):
        axes_for_terms(["esm"])             # the measured 0.3 is not zero


def test_axes_for_terms_at_esm_weight_zero_needs_no_sequence():
    axes = axes_for_terms(["esm"], weights={"esm": 0.0})
    assert [a.weight for a in axes] == [0.0]


def test_axes_for_terms_takes_a_precomputed_esm_profile():
    axes = axes_for_terms(
        ["hyd", "esm"], weights={"hyd": 3.0, "esm": 1.0},
        esm_kwargs={"profile": np.zeros((6, 20), dtype=np.float32)})
    assert [a.name for a in axes] == ["hyd", "esm"]


def test_axes_for_terms_survives_a_generator_of_terms():
    axes = axes_for_terms((t for t in ["hyd", "esm"]),
                          weights={"hyd": 3.0, "esm": 0.0})
    assert [a.name for a in axes] == ["hyd", "esm"]


def test_mot_is_still_skipped_and_esm_still_appended():
    axes = axes_for_terms(["hyd", "mot", "esm"],
                          weights={"hyd": 3.0, "mot": 2.0, "esm": 0.0})
    assert [a.name for a in axes] == ["hyd", "esm"]


def test_the_converter_does_not_shadow_fair_esm():
    """``convert`` puts the directory holding ``nudgempnn`` on sys.path, not the
    package's own directory.

    The package directory holds a subpackage called ``esm``. At the front of
    sys.path it shadows fair-esm, whose top-level name is also ``esm``, and
    then ``from ..alphabet import`` in this package's esm/ escapes its package.
    The converter is the one command that cannot run without fair-esm, so the
    shadowing broke the only thing it does.
    """
    import sys

    from nudgempnn.esm import convert as convert_mod

    package_dir = os.path.dirname(os.path.dirname(
        os.path.abspath(convert_mod.__file__)))
    assert os.path.basename(package_dir) == "nudgempnn"
    assert os.path.isdir(os.path.join(package_dir, "esm")), (
        "the shadowing this guards against depends on esm/ living here")

    # The real conversion downloads a checkpoint, so it is stubbed out; the
    # sys.path edit happens before it and is the only thing under test.
    calls = []
    original = convert_mod.convert
    before = list(sys.path)
    convert_mod.convert = lambda *a, **k: calls.append(a)
    try:
        convert_mod.main(["--model", "esm2_t6_8M_UR50D", "--out-dir", "/tmp/unused"])
        added = [p for p in sys.path if p not in before]
    finally:
        convert_mod.convert = original
        sys.path[:] = before

    assert calls, "main did not reach the conversion"
    assert package_dir not in added, (
        f"the converter put {package_dir} on sys.path, which shadows fair-esm")
    for path in added:
        assert not os.path.isdir(os.path.join(path, "esm")), (
            f"{path} holds an esm/ directory and would shadow fair-esm")


# --- the one test that needs the weights ------------------------------------

@pytest.mark.skipif(not os.environ.get("NUDGEMPNN_ESM2_DIR"),
                    reason="set NUDGEMPNN_ESM2_DIR to a converted ESM-2 to run")
def test_a_real_profile_is_centred_floored_and_the_right_shape():
    pytest.importorskip("jax")
    from nudgempnn.esm import DEFAULT_MODEL, esm_profile
    from nudgempnn.esm.weights import weights_paths

    # The directory may hold a model other than the 650M default -- the small
    # one is what a cross-environment check converts -- so honour the same
    # NUDGEMPNN_ESM2_TEST_MODEL that tests/cross_env_check.py reads, and skip
    # on the weights actually being absent rather than on the variable being
    # unset. Gating on the directory alone turned a missing checkpoint into a
    # failure.
    model = os.environ.get("NUDGEMPNN_ESM2_TEST_MODEL", DEFAULT_MODEL)
    paths = weights_paths(model, None)
    npz = paths[0] if isinstance(paths, (tuple, list)) else paths
    if not os.path.isfile(npz):
        pytest.skip(f"{model} is not converted at {npz}")

    seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
    profile = esm_profile(seq, model_name=model, mode="unmasked")

    assert profile.shape == (len(seq), 20)
    assert profile.min() >= LOGP_FLOOR
    assert profile.max() > 0
