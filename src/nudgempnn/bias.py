"""From a backbone to a bias matrix. The top of the bias-file path.

One call does the whole of it: read the PDB, work out which residues are
exposed and which are at the interface, and turn a set of axes into the
``[L, 20]`` matrix that gets added to ProteinMPNN's logits.

The geometry of the masks is computed on the **designed chain alone**, because
Rosetta splits the pose by chain before selecting layers. Including the target
would count every interface residue as buried, which is the opposite of what the
interface mask is for.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .axes import build_bias_matrix, is_running_band
from .geometry import (INTERFACE_CUTOFF, MASK_TEMPERATURE, SURFACE_CUTOFF,
                       position_weights)
from .properties import (aggregate_vector, mask_vector, property_vector,
                         residue_counts)
from .alphabet import RESTYPES
from .structure import Structure, one_hot, read_pdb


@dataclass
class BiasResult:
    """The matrix, and everything needed to explain or check it."""

    matrix: np.ndarray                    # [L, 20] in AlphaFold order
    weights: dict = field(default_factory=dict)   # burial, exposure, interface
    sequence: str = ""                    # the designed chain as it arrived
    design_chain: str = ""
    target_chains: tuple = ()
    axes: tuple = ()
    complete: np.ndarray | None = None    # [L] rows with usable geometry
    structure: Structure | None = None

    def __len__(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def nonzero_rows(self) -> int:
        """Rows with any entry at all, however small."""
        return int((np.abs(self.matrix) > 0).any(axis=1).sum())

    def biased_rows(self, threshold: float = 0.1) -> int:
        """Rows carrying a penalty of at least ``threshold`` logit units.

        The masks are soft, so a deeply buried residue gets a tiny non-zero
        entry rather than an exact zero. Counting every non-zero row would say
        the whole chain is biased when only part of it materially is.
        """
        return int((np.abs(self.matrix) >= threshold).any(axis=1).sum())

    def summary(self) -> str:
        """What the matrix does, in numbers, for a run log."""
        if not self.matrix.size:
            return "empty"
        incomplete = (0 if self.complete is None
                      else int((1.0 - self.complete).sum()))
        lines = [
            f"chain {self.design_chain}: {len(self)} residues, "
            f"{self.biased_rows()} biased by 0.1 logit units or more",
            f"  target chains: {', '.join(self.target_chains) or 'none (monomer)'}",
            f"  exposed (sum of soft weights): "
            f"{float(self.weights['exposure'].sum()):.1f} residues",
            f"  at the interface: "
            f"{float(self.weights['interface'].sum()):.1f} residues",
            f"  bias range: {float(self.matrix.min()):+.2f} to "
            f"{float(self.matrix.max()):+.2f} logit units",
        ]
        if incomplete:
            lines.append(
                f"  {incomplete} residues have incomplete backbone and get a "
                "zero row")
        return "\n".join(lines)


def mask_weights_for_chain(
    structure: Structure,
    design_chain: str,
    target_chains=None,
    temperature: float = MASK_TEMPERATURE,
    surface_cutoff: float = SURFACE_CUTOFF,
    interface_cutoff: float = INTERFACE_CUTOFF,
) -> dict:
    """Burial, exposure and interface weights for one chain of a structure.

    ``target_chains`` defaults to every other chain in the file. Pass an empty
    sequence to treat the design chain as a monomer, in which case the interface
    weight is zero everywhere and the ``*_non_interface`` masks are the plain
    ones.
    """
    chain = structure.chain(design_chain)
    if target_chains is None:
        target_chains = [c for c in structure.chain_ids if c != design_chain]
    target_chains = list(target_chains)

    bb = chain.backbone()
    mask = chain.complete

    if target_chains:
        blocks = [structure.chain(c) for c in target_chains]
        t_bb = [b.backbone() for b in blocks]
        n_t = np.concatenate([b["n"] for b in t_bb])
        ca_t = np.concatenate([b["ca"] for b in t_bb])
        c_t = np.concatenate([b["c"] for b in t_bb])
        target_mask = np.concatenate([b.complete for b in blocks])
    else:
        n_t = ca_t = c_t = target_mask = None

    return position_weights(
        bb["n"], bb["ca"], bb["c"], n_t, ca_t, c_t,
        temperature=temperature,
        surface_cutoff=surface_cutoff,
        interface_cutoff=interface_cutoff,
        mask=mask,
        target_mask=target_mask,
    )


def bias_from_structure(
    structure: Structure,
    design_chain: str,
    axes,
    target_chains=None,
    temperature: float = MASK_TEMPERATURE,
    surface_cutoff: float = SURFACE_CUTOFF,
    interface_cutoff: float = INTERFACE_CUTOFF,
) -> BiasResult:
    """Build the static bias matrix for one chain of a parsed structure.

    Raises ``ValueError`` if any axis is a running band, because that one is
    measured on the sequence being decoded and cannot go in a matrix fixed
    before decoding starts.
    """
    chain = structure.chain(design_chain)
    if target_chains is None:
        target_chains = [c for c in structure.chain_ids if c != design_chain]
    target_chains = tuple(target_chains)

    weights = mask_weights_for_chain(
        structure, design_chain, target_chains, temperature, surface_cutoff,
        interface_cutoff)

    axes = tuple(axes)
    matrix = build_bias_matrix(axes, weights, one_hot(chain.sequence))

    # a residue with no usable geometry gets a zero row, not a dropped row
    complete = chain.complete
    matrix = matrix * complete[:, None]

    return BiasResult(
        matrix=matrix,
        weights=weights,
        sequence=chain.sequence,
        design_chain=design_chain,
        target_chains=target_chains,
        axes=axes,
        complete=complete,
        structure=structure,
    )


def bias_from_pdb(path, design_chain: str, axes, name: str | None = None,
                  **kwargs) -> BiasResult:
    """Read a PDB and build the static bias matrix for one of its chains."""
    structure = read_pdb(path, name=name)
    return bias_from_structure(structure, design_chain, axes, **kwargs)


def band_specs(
    axes,
    weights: dict,
    total_length: int,
    design_positions,
    fix_pos=None,
) -> list:
    """One :func:`nudgempnn.band.build_band_arrays` description per running band.

    The arrays run over the whole complex, because that is what the sampler
    carries. Each band is measured over every position of the designed chain — a
    fixed residue still contributes to the charge being held — and pushed only
    where its mask is on, with ``fix_pos`` positions excluded because their
    residue is not being chosen.

    Args:
        axes: the full axis list; anything that is not a running band is ignored.
        weights: mask weights for the designed chain.
        total_length: residues in the whole complex, as the sampler sees it.
        design_positions: indices of the designed chain's residues in that
            concatenation, in chain order. The chain can sit anywhere in it.
        fix_pos: positions whose residue is pinned, in whole-complex indices.
    """
    bands = [a for a in axes if a.weight and is_running_band(a)]
    if not bands:
        return []

    design_positions = np.asarray(design_positions, dtype=np.int32)
    if design_positions.shape[0] != np.asarray(weights["exposure"]).shape[0]:
        raise ValueError(
            f"{design_positions.shape[0]} design positions for a mask of "
            f"{np.asarray(weights['exposure']).shape[0]} residues")
    specs = []
    for axis in bands:
        member = np.zeros(total_length, np.float32)
        member[design_positions] = 1.0
        mask = np.zeros(total_length, np.float32)
        mask[design_positions] = mask_vector(axis.mask, weights)
        if fix_pos is not None and len(np.asarray(fix_pos)) > 0:
            mask[np.asarray(fix_pos, dtype=np.int32)] = 0.0
        specs.append({
            "member": member,
            "mask": mask,
            "value": aggregate_vector(axis.aggregate or axis.property,
                                      **axis.property_kwargs),
            "direction": property_vector(axis.property, **axis.property_kwargs),
            "low": axis.target[0],
            "high": axis.target[1],
            "scale": axis.scale,
            "weight": axis.weight,
        })
    return specs


def sequence_report(sequence: str, ph: float = 7.4) -> dict:
    """The quantities the four terms act on, measured on a finished sequence.

    The scoring side: run it on a design to see what is there. Net charge is in
    elementary charges, the isoelectric point in pH units, and the motif counts
    are occurrences.
    """
    from .motifs import count_motifs
    from .properties import isoelectric_point, net_charge

    counts = residue_counts(sequence)
    out = {
        "length": len(sequence),
        "net_charge_e": net_charge(counts, ph=ph),
        "isoelectric_point": isoelectric_point(counts),
        "methionine": int(counts[RESTYPES.index("M")]),
        "tryptophan": int(counts[RESTYPES.index("W")]),
    }
    out.update(count_motifs(sequence))
    return out
