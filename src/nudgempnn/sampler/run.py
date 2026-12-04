"""``nudgempnn sample`` — run ProteinMPNN with all four terms on one backbone.

The chains go to ``prep_inputs`` in the PDB's own order, whichever one is
designed: :mod:`nudgempnn.sampler.install` finds the design chain by its ID, and
the target chains go in ``fix_pos`` so they are not redesigned.

``--seed`` goes to **both** models, so the nudged and control decodes draw the
same Gumbel noise and the only difference between the two arms is the bias. An
unseeded comparison confounds the bias with the sampling noise, which is the
thing an equal-budget control exists to rule out.
"""

from __future__ import annotations

import sys

import numpy as np

from ..axes import describe
from ..bias import sequence_report
from ..motifs import build_motif_arrays, resolve_motifs
from ..structure import read_pdb
from .install import (apply_band_bias, apply_composition_bias, design_sequence,
                      make_mpnn_model)
# Imported for its dependencies, not its name: sampling always needs haiku and
# ColabDesign, and failing here lets `nudgempnn sample` turn the ImportError
# into the install hint rather than a traceback from halfway through a run.
from .model import mk_biased_mpnn_model  # noqa: F401


def run_sample(args, axes, motif_weights, targets) -> int:
    structure = read_pdb(args.pdb)
    seed = getattr(args, "seed", None)
    design = args.design_chain
    if targets is None:
        targets = [c for c in structure.chain_ids if c != design]
    targets = list(targets)
    design_len = len(structure.chain(design))
    chains = [c for c in structure.chain_ids if c == design or c in targets]
    design_index = chains.index(design)

    motif_arrays = build_motif_arrays(resolve_motifs(motif_weights)) \
        if motif_weights else None

    model = make_mpnn_model(axes=axes, motif_arrays=motif_arrays, seed=seed)
    model.prep_inputs(
        pdb_filename=args.pdb,
        chain=",".join(chains),
        fix_pos=",".join(targets) or None,
        rm_aa=getattr(args, "rm_aa", None) or None,
    )

    delta = apply_composition_bias(
        model, axes, design,
        temperature=args.mask_temperature,
        surface_cutoff=args.surface_cutoff,
        interface_cutoff=args.interface_cutoff)
    band = apply_band_bias(
        model, axes, design,
        temperature=args.mask_temperature,
        surface_cutoff=args.surface_cutoff,
        interface_cutoff=args.interface_cutoff)

    if not args.quiet:
        print(f"{args.pdb}: designing chain {design} ({design_len} residues), "
              f"holding {', '.join(targets) or 'nothing'}", file=sys.stderr)
        print(f"  terms: {describe(axes, motif_weights)}", file=sys.stderr)
        print(f"  static matrix: "
              f"{'installed' if delta is not None else 'none (inert)'}"
              f"   running band: "
              f"{'installed' if band is not None else 'none'}"
              f"   motif kernel: "
              f"{'installed' if motif_arrays is not None else 'none'}",
              file=sys.stderr)
        print(f"  arrived at: {design_sequence(model, design)}",
              file=sys.stderr)

    out = model.sample_parallel(batch=args.num, temperature=args.temperature)
    sequences = _designed_sequences(out, design_index)

    records = [("nudged", s) for s in sequences]

    if args.control:
        control = make_mpnn_model(axes=(), motif_arrays=None, seed=seed)
        control.prep_inputs(
            pdb_filename=args.pdb,
            chain=",".join(chains),
            fix_pos=",".join(targets) or None,
            rm_aa=getattr(args, "rm_aa", None) or None,
        )
        out_c = control.sample_parallel(batch=args.num,
                                        temperature=args.temperature)
        records += [("control", s)
                    for s in _designed_sequences(out_c, design_index)]

    _report(records, args.ph)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            for i, (arm, seq) in enumerate(records, start=1):
                handle.write(f">{arm}_{i:03d}\n{seq}\n")
        if not args.quiet:
            print(f"wrote {args.out} ({len(records)} sequences)",
                  file=sys.stderr)
    return 0


def _designed_sequences(out, design_index: int) -> list:
    """The designed chain out of a ``sample_parallel`` result.

    ColabDesign returns a ``seq`` list of whole-complex sequences with the
    chains joined by ``/`` in ``prep_inputs`` order, so the designed chain is
    the ``design_index``-th field.
    """
    seqs = out.get("seq") if isinstance(out, dict) else None
    if seqs is None:
        raise KeyError(
            f"no 'seq' in the sample output; got {sorted(out) if isinstance(out, dict) else type(out)}")
    return [str(s).split("/")[design_index] for s in np.atleast_1d(seqs)]


def _report(records, ph: float) -> None:
    """What the four terms act on, per sampled sequence, and the arm means."""
    print(f"{'arm':<9}{'charge/e':>9}{'pI':>7}{'M':>4}{'W':>4}"
          f"{'deam':>6}{'isom':>6}{'glyc':>6}  sequence")
    by_arm: dict = {}
    for arm, seq in records:
        r = sequence_report(seq, ph=ph)
        by_arm.setdefault(arm, []).append(r)
        print(f"{arm:<9}{r['net_charge_e']:>9.2f}{r['isoelectric_point']:>7.2f}"
              f"{r['methionine']:>4}{r['tryptophan']:>4}"
              f"{r['deamidation']:>6}{r['isomerisation']:>6}"
              f"{r['glycosylation']:>6}  {seq}")
    if len(by_arm) > 1 or len(records) > 1:
        print()
        for arm, rows in by_arm.items():
            n = len(rows)
            print(f"{arm} mean over {n} sequence{'s' if n != 1 else ''}: "
                  f"net charge {np.mean([r['net_charge_e'] for r in rows]):+.2f} e, "
                  f"exposed-prone M+W "
                  f"{np.mean([r['methionine'] + r['tryptophan'] for r in rows]):.2f}, "
                  f"liability motifs "
                  f"{np.mean([r['deamidation'] + r['isomerisation'] + r['glycosylation'] for r in rows]):.2f}")
