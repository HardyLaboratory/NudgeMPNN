"""``--seed`` has to reach the sampler, and reach both arms with one value.

The flag was parsed and then dropped, so a run was not repeatable and the
nudged and control decodes drew different Gumbel noise. That made the control
useless for its one job: an arm difference could have been the bias or could
have been the noise, with no way to tell which.
"""

from types import SimpleNamespace

import pytest

from nudgempnn.axes import axes_for_terms
from nudgempnn.cli import build_parser
from nudgempnn.geometry import (INTERFACE_CUTOFF, MASK_TEMPERATURE,
                                SURFACE_CUTOFF)


def test_the_parser_carries_a_seed():
    parser = build_parser()
    args = parser.parse_args(["sample", "--pdb", "x.pdb",
                              "--design-chain", "A", "--seed", "7"])
    assert args.seed == 7


def test_the_seed_defaults_to_zero_so_a_run_repeats():
    parser = build_parser()
    args = parser.parse_args(["sample", "--pdb", "x.pdb",
                              "--design-chain", "A"])
    assert args.seed == 0


def _sample_args(pdb, **over):
    args = SimpleNamespace(
        pdb=str(pdb), design_chain="A", num=2, temperature=0.1,
        control=True, quiet=True, ph=7.4, out=None, rm_aa=None, seed=1234,
        mask_temperature=MASK_TEMPERATURE, surface_cutoff=SURFACE_CUTOFF,
        interface_cutoff=INTERFACE_CUTOFF)
    for key, value in over.items():
        setattr(args, key, value)
    return args


def _stub_models(monkeypatch, run_mod, design_len=22):
    """Record every ``make_mpnn_model`` call and skip the real decode."""
    calls = []

    class FakeModel:
        def prep_inputs(self, **kwargs):
            self.prepped = kwargs

        def sample_parallel(self, batch=1, temperature=0.1, **kwargs):
            return {"seq": ["A" * design_len] * batch}

    def fake_make(axes=(), motif_arrays=None, **kwargs):
        calls.append({"axes": tuple(axes), "motif_arrays": motif_arrays,
                      **kwargs})
        return FakeModel()

    monkeypatch.setattr(run_mod, "make_mpnn_model", fake_make)
    monkeypatch.setattr(run_mod, "apply_composition_bias",
                        lambda *a, **k: None)
    monkeypatch.setattr(run_mod, "apply_band_bias", lambda *a, **k: None)
    monkeypatch.setattr(run_mod, "design_sequence",
                        lambda *a, **k: "A" * design_len)
    return calls


def test_the_seed_reaches_both_the_nudged_and_the_control_model(
        complex_pdb, monkeypatch):
    pytest.importorskip(
        "colabdesign", reason="run_sample imports the Tier 2 sampler")
    from nudgempnn.sampler import run as run_mod

    calls = _stub_models(monkeypatch, run_mod)
    axes = axes_for_terms(["hyd"])
    assert run_mod.run_sample(_sample_args(complex_pdb), axes, {}, None) == 0

    assert len(calls) == 2, "one nudged model and one control model"
    assert [c["seed"] for c in calls] == [1234, 1234]
    # the nudged model carries the axes, the control carries none at all
    assert calls[0]["axes"] and not calls[1]["axes"]


def test_an_args_without_a_seed_still_runs(complex_pdb, monkeypatch):
    pytest.importorskip(
        "colabdesign", reason="run_sample imports the Tier 2 sampler")
    from nudgempnn.sampler import run as run_mod

    calls = _stub_models(monkeypatch, run_mod)
    args = _sample_args(complex_pdb)
    del args.seed
    assert run_mod.run_sample(args, axes_for_terms(["hyd"]), {}, None) == 0
    assert [c["seed"] for c in calls] == [None, None]
