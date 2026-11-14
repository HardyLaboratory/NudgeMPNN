"""Read backbone coordinates out of a PDB file, one row per residue.

The only thing that matters here is **row alignment**. A bias file is a list of
rows and ProteinMPNN matches them to residues by position, so if this parser
and ProteinMPNN's disagree about how many residues a chain has, every row after
the disagreement biases the wrong position and nothing downstream can tell.

So a residue is kept if it has **any** backbone atom, which is the most
inclusive rule and the one ProteinMPNN's own parser follows. A residue that is
missing N, CA or C has no usable geometry; it is still given a row, and that row
is zero. Dropping it instead would shift every row after it.

:func:`read_pdb` reports what it did — residues per chain, and how many had
incomplete backbone — so the counts can be compared against ProteinMPNN's.

Known gap: PDB only. mmCIF, which AlphaFold 3 and Boltz write, is not read.
Convert it first (``gemmi convert in.cif out.pdb``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Three-letter to one-letter, plus the modified residues worth accepting.
#: Selenomethionine is a methionine for every purpose here.
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C", "PYL": "K", "HSD": "H", "HSE": "H", "HSP": "H",
}

_BACKBONE = ("N", "CA", "C", "O")


@dataclass
class Residue:
    """One residue of one chain, as the file records it."""

    chain: str
    seq_id: int
    insertion: str
    name: str
    atoms: dict = field(default_factory=dict)

    @property
    def code(self) -> str:
        """One-letter code, or ``X`` for anything not a standard residue."""
        return THREE_TO_ONE.get(self.name.strip().upper(), "X")

    @property
    def complete(self) -> bool:
        """True if N, CA and C are all present, so the geometry is defined."""
        return all(a in self.atoms for a in ("N", "CA", "C"))

    @property
    def label(self) -> str:
        return f"{self.chain}{self.seq_id}{self.insertion.strip()}"


@dataclass
class Chain:
    """One chain, as a block of rows in file order."""

    id: str
    residues: list = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.residues)

    @property
    def sequence(self) -> str:
        return "".join(r.code for r in self.residues)

    @property
    def complete(self) -> np.ndarray:
        """``[L]`` in {0, 1}: which rows have usable backbone geometry."""
        return np.array([1.0 if r.complete else 0.0 for r in self.residues],
                        dtype=np.float32)

    def backbone(self) -> dict:
        """``n``, ``ca``, ``c``, ``o`` as ``[L, 3]``, zero where absent.

        A zero row is never read, because :attr:`complete` masks it out of every
        geometric sum. It is there so the row count is the residue count.
        """
        out = {}
        for atom in _BACKBONE:
            out[atom.lower()] = np.array(
                [r.atoms.get(atom, (0.0, 0.0, 0.0)) for r in self.residues],
                dtype=np.float32).reshape(len(self.residues), 3)
        return out


@dataclass
class Structure:
    """The chains of one PDB file, in the order they appear."""

    name: str
    chains: dict = field(default_factory=dict)
    skipped_altloc: int = 0

    @property
    def chain_ids(self) -> list:
        return list(self.chains)

    def chain(self, chain_id: str) -> Chain:
        if chain_id not in self.chains:
            raise KeyError(
                f"chain {chain_id!r} is not in {self.name}; "
                f"it has {', '.join(self.chain_ids) or 'no chains'}")
        return self.chains[chain_id]

    def report(self) -> str:
        """Residues per chain, and how many rows have no usable backbone.

        Compare the counts against ProteinMPNN's own parse before trusting a
        bias file: equal counts is what makes the rows line up.
        """
        lines = []
        for cid, ch in self.chains.items():
            missing = int((1.0 - ch.complete).sum())
            note = f", {missing} with incomplete backbone" if missing else ""
            lines.append(f"  chain {cid}: {len(ch)} residues{note}")
        if self.skipped_altloc:
            lines.append(f"  {self.skipped_altloc} alternate-location atoms ignored")
        return "\n".join(lines)


def read_pdb(path, name: str | None = None, model: int = 1) -> Structure:
    """Parse ``path`` into a :class:`Structure`.

    Args:
        path: a ``.pdb`` file.
        name: the key the bias file is written under. ProteinMPNN uses the
            filename without its extension, so that is the default, and it has
            to match or the lookup raises a ``KeyError`` inside ProteinMPNN.
        model: which ``MODEL`` to read, 1-based. Files without ``MODEL``
            records have one model.

    Only the first alternate location of an atom is kept — a blank or ``A``
    altloc, or failing that whichever came first.
    """
    import os

    path = str(path)
    if name is None:
        name = os.path.splitext(os.path.basename(path))[0]
    if path.lower().endswith((".cif", ".mmcif")):
        raise ValueError(
            f"{path} is mmCIF, which this reader does not handle. Convert it "
            "first: gemmi convert in.cif out.pdb")

    structure = Structure(name=name)
    index: dict = {}
    current_model = 1
    seen_model = False

    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            record = line[:6]
            if record == "MODEL ":
                seen_model = True
                try:
                    current_model = int(line[10:14])
                except ValueError:
                    current_model += 1
                continue
            if record == "ENDMDL" and seen_model and current_model == model:
                break
            if current_model != model:
                continue
            if record not in ("ATOM  ", "HETATM"):
                continue

            atom = line[12:16].strip()
            if atom not in _BACKBONE:
                continue
            res_name = line[17:20].strip().upper()
            if record == "HETATM" and res_name not in THREE_TO_ONE:
                continue
            altloc = line[16]
            chain_id = line[21].strip() or "A"
            try:
                seq_id = int(line[22:26])
            except ValueError:
                continue
            insertion = line[26]

            chain = structure.chains.setdefault(chain_id, Chain(id=chain_id))
            key = (chain_id, seq_id, insertion)
            residue = index.get(key)
            if residue is None:
                residue = Residue(chain_id, seq_id, insertion, res_name)
                index[key] = residue
                chain.residues.append(residue)

            if atom in residue.atoms:
                if altloc not in (" ", "A"):
                    structure.skipped_altloc += 1
                continue
            residue.atoms[atom] = (float(line[30:38]), float(line[38:46]),
                                   float(line[46:54]))

    if not structure.chains:
        raise ValueError(f"no backbone atoms found in {path}")
    return structure


def one_hot(sequence: str) -> np.ndarray:
    """``[L, 20]`` one-hot of ``sequence`` in AlphaFold order.

    A non-standard residue is an all-zero row, so it contributes nothing to a
    composition read off the incoming sequence.
    """
    from .alphabet import RESTYPES

    index = {aa: i for i, aa in enumerate(RESTYPES)}
    out = np.zeros((len(sequence), 20), dtype=np.float32)
    for i, aa in enumerate(sequence.upper()):
        if aa in index:
            out[i, index[aa]] = 1.0
    return out
