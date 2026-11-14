"""Synthetic PDB files, so the suite needs no data and no network."""

import numpy as np
import pytest


def atom_line(serial, atom, resname, chain, resseq, xyz, altloc=" ",
              icode=" ", record="ATOM  "):
    """One PDB ATOM record, in the fixed columns the format specifies."""
    x, y, z = xyz
    return (f"{record}{serial:5d} {atom:<4s}{altloc}{resname:3s} "
            f"{chain}{resseq:4d}{icode}   {x:8.3f}{y:8.3f}{z:8.3f}"
            "  1.00  0.00\n")


def residue_lines(serial, resname, chain, resseq, ca, atoms=("N", "CA", "C", "O"),
                  altloc=" ", icode=" ", record="ATOM  "):
    """The backbone of one residue, placed around ``ca``.

    The offsets are real bond geometry -- N-CA 1.458 A, CA-C 1.525 A, N-CA-C
    111.2 degrees -- so the virtual CB the masks are built from comes out at a
    real 1.53 A and the exposure numbers mean something.
    """
    offsets = {"N": (1.458, 0.0, 0.0), "CA": (0.0, 0.0, 0.0),
               "C": (-0.551, 1.422, 0.0), "O": (-1.408, 2.282, 0.246)}
    out = ""
    for atom in atoms:
        xyz = tuple(float(c) + float(o) for c, o in zip(ca, offsets[atom]))
        out += atom_line(serial, atom, resname, chain, resseq, xyz,
                         altloc=altloc, icode=icode, record=record)
        serial += 1
    return out, serial


ONE_TO_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
    "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
    "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
    "Y": "TYR", "V": "VAL",
}


def helix_coords(n_res, start=(0.0, 0.0, 0.0), rise=1.5, radius=2.3, turn=100.0):
    out = []
    for i in range(n_res):
        angle = np.deg2rad(turn * i)
        out.append((radius * np.cos(angle) + start[0],
                    radius * np.sin(angle) + start[1],
                    rise * i + start[2]))
    return out


def write_pdb(path, chains, start_serial=1):
    """``chains`` maps a chain id to ``(sequence, coords)``."""
    serial = start_serial
    text = ""
    for chain, (sequence, coords) in chains.items():
        for i, (aa, ca) in enumerate(zip(sequence, coords), start=1):
            block, serial = residue_lines(
                serial, ONE_TO_THREE[aa], chain, i, ca)
            text += block
        text += f"TER   {serial:5d}\n"
        serial += 1
    text += "END\n"
    path.write_text(text)
    return path


@pytest.fixture
def complex_pdb(tmp_path):
    """Two chains in contact: B is the target, A is the designed binder."""
    design = "MKWLLEAVRKSGMWDNGTKEEL"
    target = "GGSGGSGGSGGSGGSGGSGGS"
    path = tmp_path / "design.pdb"
    write_pdb(path, {
        "B": (target, helix_coords(len(target), start=(6.5, 0.0, 0.0))),
        "A": (design, helix_coords(len(design))),
    })
    return path


@pytest.fixture
def monomer_pdb(tmp_path):
    sequence = "MKWLLEAVRKSGMWDNGTKEEL"
    path = tmp_path / "monomer.pdb"
    write_pdb(path, {"A": (sequence, helix_coords(len(sequence)))})
    return path
