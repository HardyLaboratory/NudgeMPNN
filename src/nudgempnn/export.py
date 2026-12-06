"""Write the bias where ProteinMPNN or ColabDesign will read it.

Two formats, because the two codebases index their residues differently and
take the matrix through different doors.

``proteinmpnn``
    The JSON Lines file official ProteinMPNN reads with
    ``--bias_by_res_jsonl``. One line per structure::

        {"<pdb name>": {"<chain letter>": [[21 floats], ... one row per residue]}}

    21 wide, in ``ACDEFGHIKLMNPQRSTVWYX`` order. The ``<pdb name>`` key has to
    match the name ProteinMPNN gives the structure, which is the filename
    without its extension, or the lookup raises a ``KeyError`` inside
    ProteinMPNN.

    An entry is written for **every** chain, zeros for the ones not being
    designed, because ProteinMPNN indexes the dict for each designed chain and
    a missing key is a ``KeyError`` rather than a default.

``colabdesign``
    A ``.npy`` holding ``[L, 20]`` in ``ARNDCQEGHILKMFPSTWYV`` order, which is
    what ColabDesign's ``bias`` input takes.

    Add it to the existing matrix, do not replace it. ``prep_inputs`` writes
    ``omit_AAs`` into that same matrix as ``-1e6`` and the fixed-position pins
    as ``+1e7``; replacing it drops both, and the only symptom is cysteine
    quietly reappearing.

The scale is the same in both. Official ProteinMPNN computes
``softmax(logits/T + bias/T)`` and ColabDesign computes
``softmax((logits + bias)/T)``, which is the same expression, so a bias in logit
units means the same thing in either at any sampling temperature. No rescaling.
"""

from __future__ import annotations

import json

import numpy as np

from .alphabet import af_to_mpnn


def proteinmpnn_entry(result, zero_chains=True) -> dict:
    """``{name: {chain: [[21 floats], ...]}}`` for one :class:`BiasResult`.

    With ``zero_chains``, every other chain in the structure gets an all-zero
    block of the right length, so ProteinMPNN can look up any chain it decides
    to design.
    """
    structure = result.structure
    name = structure.name if structure is not None else "design"
    rows = af_to_mpnn(result.matrix)
    blocks = {result.design_chain: np.asarray(rows, dtype=np.float64).tolist()}

    if zero_chains and structure is not None:
        for cid, chain in structure.chains.items():
            if cid == result.design_chain:
                continue
            blocks[cid] = np.zeros((len(chain), 21)).tolist()

    return {name: blocks}


def write_proteinmpnn(path, results, zero_chains=True) -> int:
    """Write a ``bias_by_res_jsonl`` file. Returns the number of lines.

    ``results`` is one :class:`BiasResult` or an iterable of them. Several
    results for the same structure name are merged into one line, so a complex
    with two designed chains is one entry with two blocks.
    """
    # Test for the attribute proteinmpnn_entry reads, not for a type: a
    # generator is an iterable of results and must not be wrapped, while a
    # single result reloaded into a new class still must be.
    if hasattr(results, "matrix"):
        results = [results]

    merged: dict = {}
    for result in results:
        for name, blocks in proteinmpnn_entry(result, zero_chains).items():
            merged.setdefault(name, {}).update(blocks)

    with open(path, "w", encoding="utf-8") as handle:
        for name, blocks in merged.items():
            handle.write(json.dumps({name: blocks}) + "\n")
    return len(merged)


def write_colabdesign(path, result) -> str:
    """Write the ``[L, 20]`` AlphaFold-order matrix as a ``.npy``."""
    np.save(path, np.asarray(result.matrix, dtype=np.float32))
    return str(path)


def write_report(path, result) -> str:
    """A tab-separated row per residue: what it is and why it was biased.

    Columns: the residue label as the PDB numbers it, its one-letter code,
    burial count, soft exposure, soft interface membership, whether the backbone
    was complete, and the most negative entry of its bias row with the residue
    that entry discourages.
    """
    from .alphabet import RESTYPES

    matrix = np.asarray(result.matrix)
    burial = np.asarray(result.weights["burial"])
    exposure = np.asarray(result.weights["exposure"])
    interface = np.asarray(result.weights["interface"])
    residues = (result.structure.chain(result.design_chain).residues
                if result.structure is not None else [])

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("residue\tcode\tburial\texposure\tinterface\tbackbone"
                     "\tmin_bias_logit\tdiscourages\n")
        for i in range(matrix.shape[0]):
            label = residues[i].label if i < len(residues) else str(i + 1)
            code = residues[i].code if i < len(residues) else "?"
            row = matrix[i]
            j = int(np.argmin(row))
            complete = ("complete" if result.complete is None
                        or result.complete[i] else "incomplete")
            handle.write(
                f"{label}\t{code}\t{burial[i]:.3f}\t{exposure[i]:.3f}\t"
                f"{interface[i]:.3f}\t{complete}\t{row[j]:+.3f}\t"
                f"{RESTYPES[j] if row[j] < 0 else '-'}\n")
    return str(path)
