"""The two output formats, and the schema each consumer expects."""

import json

import numpy as np
import pytest

from nudgempnn.alphabet import AF_ALPHABET, MPNN_ALPHABET, RESTYPES
from nudgempnn.axes import axes_for_terms
from nudgempnn.bias import bias_from_pdb
from nudgempnn.export import (proteinmpnn_entry, write_colabdesign,
                              write_proteinmpnn, write_report)


@pytest.fixture
def result(complex_pdb):
    return bias_from_pdb(complex_pdb, "A", axes_for_terms(["hyd", "ox"]))


def test_the_jsonl_schema_is_name_chain_rows(result, tmp_path):
    """``{"<pdb name>": {"<chain>": [[21 floats], ...]}}``, which is what
    ProteinMPNN's tied_featurize indexes as bias_by_res_dict[name][letter]."""
    path = tmp_path / "bias.jsonl"
    lines = write_proteinmpnn(path, result)
    assert lines == 1

    text = path.read_text().strip().splitlines()
    assert len(text) == 1
    entry = json.loads(text[0])
    assert list(entry) == ["design"]
    assert set(entry["design"]) == {"A", "B"}
    rows = entry["design"]["A"]
    assert len(rows) == 22
    assert all(len(r) == 21 for r in rows)


def test_a_generator_of_results_is_iterated_not_wrapped(result, tmp_path):
    """The signature takes one result or an iterable of them, and a generator
    is an iterable. Testing the container for list-or-tuple wrapped the
    generator itself as a single result, which then had no ``matrix``."""
    path = tmp_path / "bias.jsonl"
    assert write_proteinmpnn(path, (r for r in [result])) == 1
    entry = json.loads(path.read_text().strip())
    assert len(entry["design"]["A"]) == 22


def test_one_result_is_wrapped_whatever_class_it_came_from(result, tmp_path):
    """A single result is recognised by what it carries, not by its class.

    Reloading :mod:`nudgempnn.bias` in a session rebinds ``BiasResult`` to a new
    class, and a result built after that is no longer an instance of the one
    this module imported. Testing the class sent it to the iteration branch and
    raised ``TypeError`` instead of writing the file.
    """
    reloaded = type("BiasResult", (), {})()
    for field in ("matrix", "structure", "design_chain"):
        setattr(reloaded, field, getattr(result, field))

    path = tmp_path / "bias.jsonl"
    assert write_proteinmpnn(path, reloaded) == 1
    entry = json.loads(path.read_text().strip())
    assert len(entry["design"]["A"]) == 22


def test_every_chain_gets_a_block_so_a_lookup_cannot_keyerror(result, tmp_path):
    """ProteinMPNN indexes the dict for each designed chain, and a missing key
    raises rather than defaulting to zeros."""
    path = tmp_path / "bias.jsonl"
    write_proteinmpnn(path, result)
    entry = json.loads(path.read_text().strip())
    assert len(entry["design"]["B"]) == 21
    assert np.asarray(entry["design"]["B"]).sum() == 0.0


def test_the_rows_are_permuted_into_proteinmpnn_order(result, tmp_path):
    path = tmp_path / "bias.jsonl"
    write_proteinmpnn(path, result)
    rows = np.asarray(json.loads(path.read_text().strip())["design"]["A"])

    for i in range(result.matrix.shape[0]):
        for j, aa in enumerate(RESTYPES):
            assert rows[i, MPNN_ALPHABET.index(aa)] == pytest.approx(
                float(result.matrix[i, j]), abs=1e-6), f"{i} {aa}"
    # the unknown column is never biased
    assert rows[:, MPNN_ALPHABET.index("X")].sum() == 0.0


def test_a_tryptophan_penalty_lands_on_tryptophan(result, tmp_path):
    """The concrete check that the permutation survives the file."""
    path = tmp_path / "bias.jsonl"
    write_proteinmpnn(path, result)
    rows = np.asarray(json.loads(path.read_text().strip())["design"]["A"])

    w_af = RESTYPES.index("W")
    w_mpnn = MPNN_ALPHABET.index("W")
    assert w_af != w_mpnn
    biased = np.where(result.matrix[:, w_af] < -1e-6)[0]
    assert biased.size > 0, "the test sequence should have an exposed W"
    for i in biased:
        assert rows[i, w_mpnn] < -1e-6
        # valine sits at the AlphaFold index tryptophan came from
        assert rows[i, MPNN_ALPHABET.index("V")] != pytest.approx(
            float(result.matrix[i, w_af]))


def test_a_custom_name_is_what_gets_written(complex_pdb, tmp_path):
    result = bias_from_pdb(complex_pdb, "A", axes_for_terms(["hyd"]),
                           name="my_backbone")
    path = tmp_path / "bias.jsonl"
    write_proteinmpnn(path, result)
    assert list(json.loads(path.read_text().strip())) == ["my_backbone"]


def test_two_designed_chains_merge_into_one_line(complex_pdb, tmp_path):
    a = bias_from_pdb(complex_pdb, "A", axes_for_terms(["hyd"]))
    b = bias_from_pdb(complex_pdb, "B", axes_for_terms(["hyd"]))
    path = tmp_path / "bias.jsonl"
    lines = write_proteinmpnn(path, [a, b], zero_chains=False)
    assert lines == 1
    entry = json.loads(path.read_text().strip())
    assert set(entry["design"]) == {"A", "B"}
    assert len(entry["design"]["A"]) == 22
    assert len(entry["design"]["B"]) == 21


def test_the_colabdesign_format_is_l_by_20_in_alphafold_order(result, tmp_path):
    path = tmp_path / "bias.npy"
    write_colabdesign(path, result)
    loaded = np.load(path)
    assert loaded.shape == (22, 20)
    np.testing.assert_allclose(loaded, result.matrix, atol=0)
    assert AF_ALPHABET[:20] == "".join(RESTYPES)


def test_the_two_formats_hold_the_same_numbers(result, tmp_path):
    jsonl = tmp_path / "bias.jsonl"
    npy = tmp_path / "bias.npy"
    write_proteinmpnn(jsonl, result)
    write_colabdesign(npy, result)

    rows = np.asarray(json.loads(jsonl.read_text().strip())["design"]["A"])
    loaded = np.load(npy)
    for j, aa in enumerate(RESTYPES):
        np.testing.assert_allclose(rows[:, MPNN_ALPHABET.index(aa)],
                                   loaded[:, j], atol=1e-6)


def test_the_report_has_a_row_per_residue(result, tmp_path):
    path = tmp_path / "report.tsv"
    write_report(path, result)
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 23                        # header plus 22 residues
    assert lines[0].split("\t")[0] == "residue"
    first = lines[1].split("\t")
    assert first[0] == "A1"
    assert first[1] == "M"
    assert len(first) == 8


def test_proteinmpnn_entry_can_skip_the_zero_chains(result):
    entry = proteinmpnn_entry(result, zero_chains=False)
    assert set(entry["design"]) == {"A"}
