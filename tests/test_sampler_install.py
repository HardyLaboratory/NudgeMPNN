"""Reading a prepped model, which is numpy over two of its attributes.

These run without ColabDesign: the helpers under test touch only
``pdb["idx"]["chain"]`` and ``_inputs["S"]``, so a stub carrying those two is a
prepped model as far as they are concerned.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from nudgempnn.sampler import design_positions, design_sequence


def _prepped(chains, sequence_indices):
    return SimpleNamespace(
        pdb={"idx": {"chain": np.asarray(chains)}},
        _inputs={"S": np.asarray(sequence_indices, dtype=np.int32)},
    )


def test_an_unknown_residue_reads_as_x_not_as_valine():
    """``_inputs["S"]`` has 21 columns and the 21st is the unknown residue.

    The index was clipped to 19, so an unknown residue was reported as the last
    amino acid of the alphabet: the run log named a valine that is not in the
    structure.
    """
    model = _prepped(["A", "A", "A"], [0, 20, 19])
    assert design_sequence(model, "A") == "AXV"


def test_the_sequence_is_read_off_the_named_chain_wherever_it_sits():
    model = _prepped(["B", "B", "A", "A"], [0, 1, 2, 3])
    assert design_sequence(model, "A") == "ND"
    assert design_sequence(model, "B") == "AR"
    assert design_positions(model, "A").tolist() == [2, 3]


def test_a_chain_that_is_not_there_names_the_ones_that_are():
    model = _prepped(["A", "A"], [0, 1])
    with pytest.raises(ValueError, match="not in the prepped model"):
        design_positions(model, "Z")
