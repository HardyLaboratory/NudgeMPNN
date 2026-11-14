"""The PDB reader. Row alignment is the only thing that matters here."""

import numpy as np
import pytest

from nudgempnn.structure import THREE_TO_ONE, one_hot, read_pdb
from conftest import atom_line, helix_coords, residue_lines


def test_reads_both_chains_in_file_order(complex_pdb):
    s = read_pdb(complex_pdb)
    assert s.chain_ids == ["B", "A"]
    assert s.name == "design"
    assert len(s.chain("A")) == 22
    assert s.chain("A").sequence == "MKWLLEAVRKSGMWDNGTKEEL"


def test_name_defaults_to_the_filename_proteinmpnn_uses(complex_pdb):
    """ProteinMPNN names a structure after its filename without the extension,
    and the bias file is keyed on that name."""
    assert read_pdb(complex_pdb).name == "design"
    assert read_pdb(complex_pdb, name="other").name == "other"


def test_backbone_is_l_by_3_per_atom(complex_pdb):
    bb = read_pdb(complex_pdb).chain("A").backbone()
    assert set(bb) == {"n", "ca", "c", "o"}
    for arr in bb.values():
        assert arr.shape == (22, 3)


def test_missing_chain_names_the_ones_that_are_there(complex_pdb):
    with pytest.raises(KeyError, match="B, A"):
        read_pdb(complex_pdb).chain("Z")


def test_an_incomplete_residue_keeps_its_row(tmp_path):
    """Dropping it would shift every row after it, and the bias would then
    apply to the wrong residues with nothing downstream able to tell."""
    text = ""
    serial = 1
    coords = helix_coords(5)
    for i, ca in enumerate(coords, start=1):
        atoms = ("CA",) if i == 3 else ("N", "CA", "C", "O")
        block, serial = residue_lines(serial, "ALA", "A", i, ca, atoms=atoms)
        text += block
    path = tmp_path / "gap.pdb"
    path.write_text(text + "END\n")

    chain = read_pdb(path).chain("A")
    assert len(chain) == 5                       # the row count is preserved
    assert chain.sequence == "AAAAA"
    np.testing.assert_array_equal(
        chain.complete, [1.0, 1.0, 0.0, 1.0, 1.0])
    assert not chain.residues[2].complete


def test_insertion_codes_are_separate_residues(tmp_path):
    text = ""
    serial = 1
    for icode in (" ", "A", "B"):
        block, serial = residue_lines(serial, "GLY", "H", 52, (0.0, 0.0, 0.0),
                                      icode=icode)
        text += block
    path = tmp_path / "ins.pdb"
    path.write_text(text + "END\n")
    chain = read_pdb(path).chain("H")
    assert len(chain) == 3
    assert [r.label for r in chain.residues] == ["H52", "H52A", "H52B"]


def test_only_the_first_altloc_of_an_atom_is_kept(tmp_path):
    text = (atom_line(1, "N", "SER", "A", 1, (0.0, 0.0, 0.0), altloc="A")
            + atom_line(2, "CA", "SER", "A", 1, (1.0, 0.0, 0.0), altloc="A")
            + atom_line(3, "CA", "SER", "A", 1, (9.0, 9.0, 9.0), altloc="B")
            + atom_line(4, "C", "SER", "A", 1, (2.0, 0.0, 0.0), altloc="A")
            + "END\n")
    path = tmp_path / "alt.pdb"
    path.write_text(text)
    s = read_pdb(path)
    chain = s.chain("A")
    assert len(chain) == 1
    np.testing.assert_allclose(chain.residues[0].atoms["CA"], (1.0, 0.0, 0.0))
    assert s.skipped_altloc == 1


def test_only_the_first_model_is_read(tmp_path):
    coords = helix_coords(3)
    text = "MODEL        1\n"
    block, serial = residue_lines(1, "ALA", "A", 1, coords[0])
    text += block
    text += "ENDMDL\nMODEL        2\n"
    block, serial = residue_lines(serial, "GLY", "A", 1, coords[1])
    text += block + "ENDMDL\nEND\n"
    path = tmp_path / "models.pdb"
    path.write_text(text)
    chain = read_pdb(path).chain("A")
    assert chain.sequence == "A"


def test_selenomethionine_reads_as_methionine(tmp_path):
    block, _ = residue_lines(1, "MSE", "A", 1, (0.0, 0.0, 0.0),
                             record="HETATM")
    path = tmp_path / "mse.pdb"
    path.write_text(block + "END\n")
    assert read_pdb(path).chain("A").sequence == "M"
    assert THREE_TO_ONE["MSE"] == "M"


def test_a_non_standard_hetatm_is_skipped(tmp_path):
    block, serial = residue_lines(1, "ALA", "A", 1, (0.0, 0.0, 0.0))
    ligand, _ = residue_lines(serial, "IHP", "A", 900, (5.0, 5.0, 5.0),
                              record="HETATM")
    path = tmp_path / "lig.pdb"
    path.write_text(block + ligand + "END\n")
    assert read_pdb(path).chain("A").sequence == "A"


def test_mmcif_says_what_to_do_about_it(tmp_path):
    path = tmp_path / "model.cif"
    path.write_text("data_x\n")
    with pytest.raises(ValueError, match="gemmi convert"):
        read_pdb(path)


def test_a_file_with_no_backbone_raises(tmp_path):
    path = tmp_path / "empty.pdb"
    path.write_text("REMARK nothing here\nEND\n")
    with pytest.raises(ValueError, match="no backbone atoms"):
        read_pdb(path)


def test_report_states_the_counts_to_check_against_proteinmpnn(complex_pdb):
    text = read_pdb(complex_pdb).report()
    assert "chain A: 22 residues" in text
    assert "chain B: 21 residues" in text


def test_one_hot_zeroes_a_non_standard_residue():
    m = one_hot("AXK")
    assert m.shape == (3, 20)
    assert m[0].sum() == 1.0
    assert m[1].sum() == 0.0
    assert m[2].sum() == 1.0
