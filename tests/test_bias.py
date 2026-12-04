"""Backbone to matrix, end to end."""

import numpy as np
import pytest

from nudgempnn.alphabet import RESTYPES
from nudgempnn.axes import axes_for_terms, term_axis
from nudgempnn.bias import (band_specs, bias_from_pdb, mask_weights_for_chain,
                            sequence_report)
from nudgempnn.structure import read_pdb


def test_the_matrix_has_one_row_per_residue(complex_pdb):
    result = bias_from_pdb(complex_pdb, "A", axes_for_terms(["hyd", "ox"]))
    assert result.matrix.shape == (22, 20)
    assert len(result) == 22
    assert result.design_chain == "A"
    assert result.target_chains == ("B",)


def test_only_apolar_and_oxidisable_residues_are_discouraged(complex_pdb):
    result = bias_from_pdb(complex_pdb, "A", axes_for_terms(["hyd", "ox"]))
    negative = {RESTYPES[i] for i in range(20)
                if (result.matrix[:, i] < -1e-6).any()}
    assert negative <= set("ACFGILMPVWY")
    assert "K" not in negative and "D" not in negative


def test_the_bias_is_never_positive_for_the_two_penalise_terms(complex_pdb):
    result = bias_from_pdb(complex_pdb, "A", axes_for_terms(["hyd", "ox"]))
    assert result.matrix.max() <= 1e-6


def test_the_push_never_approaches_the_omit_pins(complex_pdb):
    """prep_inputs writes omit_AAs at -1e6 and fixed positions at +1e7 into the
    same matrix. A few logit units cannot outvote either, which is what makes
    adding to that matrix safe."""
    result = bias_from_pdb(complex_pdb, "A",
                           axes_for_terms(["hyd", "ox"],
                                          weights={"hyd": 3.0, "ox": 3.0}))
    assert np.abs(result.matrix).max() < 100.0


def test_a_target_chain_changes_the_interface_mask(complex_pdb):
    with_target = bias_from_pdb(complex_pdb, "A", axes_for_terms(["hyd"]))
    as_monomer = bias_from_pdb(complex_pdb, "A", axes_for_terms(["hyd"]),
                               target_chains=[])
    assert with_target.weights["interface"].max() > 0.5
    assert as_monomer.weights["interface"].max() == 0.0
    # the interface rows are spared in one and not the other
    assert np.abs(with_target.matrix).sum() < np.abs(as_monomer.matrix).sum()


def test_a_monomer_file_has_no_interface(monomer_pdb):
    result = bias_from_pdb(monomer_pdb, "A", axes_for_terms(["hyd"]))
    assert result.target_chains == ()
    assert result.weights["interface"].max() == 0.0


def test_the_mask_geometry_uses_the_design_chain_alone(complex_pdb):
    """Rosetta splits the pose by chain before selecting layers. Including the
    target would count every interface residue as buried."""
    structure = read_pdb(complex_pdb)
    with_target = mask_weights_for_chain(structure, "A", ["B"])
    alone = mask_weights_for_chain(structure, "A", [])
    np.testing.assert_allclose(with_target["burial"], alone["burial"], atol=0)


def test_an_incomplete_residue_gets_a_zero_row(tmp_path):
    from conftest import helix_coords, residue_lines

    text = ""
    serial = 1
    for i, ca in enumerate(helix_coords(8), start=1):
        atoms = ("CA",) if i == 4 else ("N", "CA", "C", "O")
        block, serial = residue_lines(serial, "LEU", "A", i, ca, atoms=atoms)
        text += block
    path = tmp_path / "gap.pdb"
    path.write_text(text + "END\n")

    result = bias_from_pdb(path, "A", axes_for_terms(["hyd"]))
    assert result.matrix.shape == (8, 20)
    assert not result.matrix[3].any()
    assert result.matrix[0].any()


def test_zero_weights_give_an_exactly_zero_matrix(complex_pdb):
    result = bias_from_pdb(complex_pdb, "A",
                           axes_for_terms(["hyd", "ox"],
                                          weights={"hyd": 0.0, "ox": 0.0}))
    assert not result.matrix.any()
    assert result.nonzero_rows == 0
    assert result.biased_rows() == 0


def test_summary_states_the_numbers(complex_pdb):
    result = bias_from_pdb(complex_pdb, "A", axes_for_terms(["hyd", "ox"]))
    text = result.summary()
    assert "chain A: 22 residues" in text
    assert "logit units or more" in text
    # the soft mask never reaches exactly zero, so the two counts differ
    assert result.biased_rows() <= result.nonzero_rows
    assert "logit units" in text
    assert "target chains: B" in text


def test_band_specs_run_over_the_whole_complex(complex_pdb):
    structure = read_pdb(complex_pdb)
    weights = mask_weights_for_chain(structure, "A", ["B"])
    axes = [term_axis("chg", 1.0)]
    specs = band_specs(axes, weights, total_length=43,
                       design_positions=np.arange(21, 43))
    assert len(specs) == 1
    spec = specs[0]
    assert spec["member"].shape == (43,)
    # measured over every designed position, including fixed ones
    assert spec["member"][:21].sum() == 0.0
    assert spec["member"][21:].sum() == 22.0
    assert spec["low"] == -2.0 and spec["high"] == 2.0


def test_band_specs_drop_fixed_positions_from_the_push(complex_pdb):
    structure = read_pdb(complex_pdb)
    weights = mask_weights_for_chain(structure, "A", ["B"])
    specs = band_specs([term_axis("chg", 1.0)], weights, total_length=43,
                       design_positions=np.arange(21, 43), fix_pos=np.arange(21))
    assert specs[0]["mask"][:21].sum() == 0.0


def test_band_specs_are_empty_without_a_band(complex_pdb):
    structure = read_pdb(complex_pdb)
    weights = mask_weights_for_chain(structure, "A", ["B"])
    assert band_specs(axes_for_terms(["hyd", "ox"]), weights, 43, 21) == []


def test_sequence_report_measures_all_four_quantities():
    r = sequence_report("MKWLLEAVRKSGMWDNGTKEEL")
    assert r["length"] == 22
    assert r["methionine"] == 2
    assert r["tryptophan"] == 2
    assert r["deamidation"] == 1          # the NG in ...DNGT...
    assert r["glycosylation"] == 1        # N-G-T
    assert isinstance(r["net_charge_e"], float)
    assert 0.0 < r["isoelectric_point"] < 14.0


class _PreppedModel:
    """The slice of a prepped ColabDesign model the installers read."""

    def __init__(self, chains, lengths, fix=()):
        rng = np.random.default_rng(0)
        n = sum(lengths)
        self.pdb = {"idx": {"chain": np.array(
            [c for c, k in zip(chains, lengths) for _ in range(k)])}}
        self._inputs = {"X": rng.normal(scale=6.0, size=(n, 4, 3)),
                        "S": rng.integers(0, 20, n),
                        "bias": np.zeros((n, 20)),
                        "fix_pos": np.asarray(fix, dtype=np.int32)}


def test_the_design_chain_can_be_first_middle_or_last():
    from nudgempnn.sampler import design_positions

    model = _PreppedModel("ABC", [5, 7, 3])
    assert list(design_positions(model, "A")) == list(range(0, 5))
    assert list(design_positions(model, "B")) == list(range(5, 12))
    assert list(design_positions(model, "C")) == list(range(12, 15))
    with pytest.raises(ValueError, match="chain 'Z'"):
        design_positions(model, "Z")


def test_the_bias_lands_on_the_named_chain_wherever_it_sits():
    from nudgempnn.sampler import apply_composition_bias

    model = _PreppedModel("AB", [9, 6])
    delta = apply_composition_bias(model, axes_for_terms(["hyd"]), "A")
    assert delta.any(axis=1)[:9].any(), "chain A, first in the model, is biased"
    assert not delta[9:].any(), "chain B is untouched"
    assert np.array_equal(model._inputs["bias"], delta)
