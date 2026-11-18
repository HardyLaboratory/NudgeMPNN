"""The ``nudgempnn`` command line.

    nudgempnn bias --pdb design.pdb --design-chain A --terms hyd,ox \
        --format proteinmpnn --out bias_by_res.jsonl

    nudgempnn terms
    nudgempnn score --seq MKVL...        # or --pdb design.pdb --chain A
    nudgempnn sample --pdb design.pdb --design-chain A --terms hyd,ox,chg,mot
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .axes import (MEASURED_CHARGE_BAND, MEASURED_CHARGE_PH,
                   MEASURED_CHARGE_SCALE, MEASURED_WEIGHTS, PROFILE_TERMS,
                   SAMPLER_TERMS, STATIC_TERMS, TERM_NOTES, TERMS,
                   axes_for_terms, describe)
from .geometry import INTERFACE_CUTOFF, MASK_TEMPERATURE, SURFACE_CUTOFF


def _term_list(value: str) -> list:
    terms = [t.strip() for t in value.split(",") if t.strip()]
    unknown = [t for t in terms if t not in TERMS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown term(s) {', '.join(unknown)}; known: {', '.join(TERMS)}")
    return terms


def _weight_overrides(values) -> dict:
    out = {}
    for item in values or []:
        if "=" not in item:
            raise SystemExit(
                f"--weight takes TERM=VALUE, got {item!r}")
        term, _, raw = item.partition("=")
        term = term.strip()
        if term not in TERMS:
            raise SystemExit(
                f"unknown term {term!r}; known: {', '.join(TERMS)}")
        out[term] = float(raw)
    return out


def _band(value: str) -> tuple:
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--charge-band takes LOW,HIGH in e")
    return (float(parts[0]), float(parts[1]))


def _add_common(parser):
    parser.add_argument("--pdb", required=True, help="the backbone, a .pdb file")
    parser.add_argument("--design-chain", required=True,
                        help="the chain whose sequence ProteinMPNN will design")
    parser.add_argument("--target-chain", action="append", default=None,
                        help="a chain held fixed; repeatable. Default: every "
                             "other chain in the file. Pass --monomer for none")
    parser.add_argument("--monomer", action="store_true",
                        help="treat the design chain as a monomer, so the "
                             "interface mask is off")
    parser.add_argument("--terms", type=_term_list, default=["hyd", "ox"],
                        help="comma-separated, from: " + ", ".join(TERMS)
                             + " (default hyd,ox)")
    parser.add_argument("--weight", action="append", metavar="TERM=VALUE",
                        help="override a term's weight in logit units; "
                             "repeatable. Defaults are the measured weights")
    parser.add_argument("--ph", type=float, default=MEASURED_CHARGE_PH,
                        help=f"pH for the charge terms (default {MEASURED_CHARGE_PH})")
    parser.add_argument("--charge-band", type=_band, default=MEASURED_CHARGE_BAND,
                        metavar="LOW,HIGH",
                        help="net-charge band in e (default "
                             f"{MEASURED_CHARGE_BAND[0]:g},{MEASURED_CHARGE_BAND[1]:g})")
    parser.add_argument("--charge-scale", type=float, default=MEASURED_CHARGE_SCALE,
                        help="charge units at which the band push saturates "
                             f"(default {MEASURED_CHARGE_SCALE:g})")
    parser.add_argument("--mask-temperature", type=float, default=MASK_TEMPERATURE,
                        help="softness of the surface-membership sigmoid "
                             f"(default {MASK_TEMPERATURE})")
    parser.add_argument("--surface-cutoff", type=float, default=SURFACE_CUTOFF,
                        help=f"burial below which a residue is surface "
                             f"(default {SURFACE_CUTOFF})")
    parser.add_argument("--interface-cutoff", type=float, default=INTERFACE_CUTOFF,
                        help="CB-CB distance in Angstrom counting as a "
                             f"cross-chain contact (default {INTERFACE_CUTOFF})")
    parser.add_argument("--esm-model", default=None,
                        help="ESM-2 model for the 'esm' term "
                             "(default esm2_t33_650M_UR50D)")
    parser.add_argument("--esm-weights-dir", default=None,
                        help="where the converted ESM-2 .npz lives; defaults to "
                             "$NUDGEMPNN_ESM2_DIR, then ~/.cache/nudgempnn/esm2")
    parser.add_argument("--esm-mode", default="masked_full",
                        choices=("masked_full", "unmasked"),
                        help="masked_full is L forward passes and the "
                             "masked-marginal estimate; unmasked is one pass "
                             "and sharper than it should be")
    parser.add_argument("--esm-mask", default="all",
                        help="mask rule for the esm axis (default all: "
                             "naturalness has no interface asymmetry)")
    parser.add_argument("--quiet", action="store_true", help="no summary on stderr")


def _resolve(args):
    """Axes, motif weights and target chains from parsed arguments."""
    from .motifs import measured_motif_weights

    overrides = _weight_overrides(args.weight)
    weights = dict(MEASURED_WEIGHTS)
    weights.update(overrides)

    esm_sequence, esm_kwargs = None, {}
    if "esm" in args.terms:
        if "esm" not in overrides:
            raise SystemExit(
                "--terms esm needs a weight: it was not in the screen the other "
                "four terms were scored on, so there is no measured default.\n"
                "Pass one, e.g. --weight esm=1.0")
        # The profile is conditioned on the sequence the backbone arrives with,
        # which is in the file we are about to read anyway.
        from .structure import read_pdb

        esm_sequence = read_pdb(args.pdb).chain(args.design_chain).sequence
        # None means "not given": let esm_axis keep its own defaults.
        esm_kwargs = {k: v for k, v in
                      {"model_name": args.esm_model, "mode": args.esm_mode,
                       "weights_dir": args.esm_weights_dir,
                       "mask": args.esm_mask}.items() if v is not None}

    axes = axes_for_terms(
        [t for t in args.terms if t != "mot"],
        weights=weights,
        ph=args.ph,
        charge_band=args.charge_band,
        charge_scale=args.charge_scale,
        esm_sequence=esm_sequence,
        esm_kwargs=esm_kwargs,
    )
    motif_weights = (measured_motif_weights(weights["mot"])
                     if "mot" in args.terms else {})
    targets = [] if args.monomer else args.target_chain
    return axes, motif_weights, targets


def cmd_terms(args) -> int:
    print("The four measured terms, and the weight each was validated at,")
    print("plus one unmeasured term you must weight yourself.\n")
    print(f"{'term':<6}{'weight':<11}what it does")
    for term in TERMS:
        weight = MEASURED_WEIGHTS.get(term)
        shown = f"{weight:<11.3g}" if weight is not None else f"{'unmeasured':<11}"
        print(f"{term:<6}{shown}{TERM_NOTES[term]}")
    print()
    print("Static matrix, works with any ProteinMPNN today:")
    print("  " + ", ".join(STATIC_TERMS))
    print("Measured on the sequence while it is being decoded, so these need")
    print("the patched sampler (pip install 'nudgeMPNN[sampler]'):")
    print("  " + ", ".join(SAMPLER_TERMS))
    print("A profile fixed before decoding, so it exports like the static")
    print("terms, but read off a language model (pip install 'nudgeMPNN[esm]'")
    print("plus converted weights, and no measured weight -- set one):")
    print("  " + ", ".join(PROFILE_TERMS))
    print()
    print("The best measured pair is hyd + mot: 1.987 against 2.035 for all")
    print("four terms at a third weight, which is a tie inside the 0.048 tie")
    print("band. One of those two needs the sampler.")
    print()
    print(f"Net charge band: {MEASURED_CHARGE_BAND[0]:g} to "
          f"{MEASURED_CHARGE_BAND[1]:g} e at pH {MEASURED_CHARGE_PH}, "
          f"scale {MEASURED_CHARGE_SCALE:g} e.")
    return 0


def cmd_bias(args) -> int:
    from .bias import bias_from_pdb
    from .export import write_colabdesign, write_proteinmpnn, write_report

    axes, motif_weights, targets = _resolve(args)

    blocked = [t for t in args.terms if t in SAMPLER_TERMS]
    if blocked:
        print(
            f"error: {', '.join(blocked)} cannot go in a bias file.\n"
            "\n"
            "  chg is a running total over the sequence being decoded, and mot\n"
            "  depends on what lands at the neighbouring position. Neither\n"
            "  exists before decoding starts, so neither can be a fixed matrix.\n"
            "\n"
            f"Write the file with the static terms: --terms "
            f"{','.join(t for t in args.terms if t in STATIC_TERMS) or 'hyd,ox'}\n"
            "Or run the patched sampler, which does all four:\n"
            "  pip install 'nudgeMPNN[sampler]'\n"
            f"  nudgempnn sample --pdb {args.pdb} --design-chain "
            f"{args.design_chain} --terms {','.join(args.terms)}",
            file=sys.stderr)
        return 2

    if not any(a.weight for a in axes):
        print("error: every selected term is at weight 0, so the bias would be "
              "an all-zero matrix. Set --weight TERM=VALUE.", file=sys.stderr)
        return 2

    result = bias_from_pdb(
        args.pdb, args.design_chain, axes,
        name=args.name,
        target_chains=targets,
        temperature=args.mask_temperature,
        surface_cutoff=args.surface_cutoff,
        interface_cutoff=args.interface_cutoff,
    )

    if args.format == "proteinmpnn":
        lines = write_proteinmpnn(args.out, result)
        written = f"{args.out} ({lines} structure{'s' if lines != 1 else ''}, " \
                  f"21 columns, ProteinMPNN order)"
    else:
        write_colabdesign(args.out, result)
        written = f"{args.out} ([{len(result)}, 20], AlphaFold order)"

    if args.report:
        write_report(args.report, result)

    if not args.quiet:
        print(result.structure.report(), file=sys.stderr)
        print(result.summary(), file=sys.stderr)
        print(f"  terms: {describe(axes, motif_weights)}", file=sys.stderr)
        print(f"wrote {written}", file=sys.stderr)
        if args.format == "proteinmpnn":
            print(f"  the key is {result.structure.name!r}; ProteinMPNN names a "
                  "structure after its filename without the extension, so keep "
                  "the names in step", file=sys.stderr)
    return 0


def cmd_score(args) -> int:
    import json

    from .bias import sequence_report
    from .structure import read_pdb

    if args.seq:
        sequences = {"sequence": args.seq.strip().upper()}
    else:
        structure = read_pdb(args.pdb)
        chains = [args.chain] if args.chain else structure.chain_ids
        sequences = {c: structure.chain(c).sequence for c in chains}

    out = {name: sequence_report(seq, ph=args.ph)
           for name, seq in sequences.items()}
    print(json.dumps(out, indent=2))
    return 0


def cmd_sample(args) -> int:
    try:
        from .sampler.run import run_sample
    except ImportError as exc:
        print(
            f"error: the patched sampler needs ColabDesign and JAX ({exc}).\n"
            "  pip install 'nudgeMPNN[sampler]'\n"
            "and see the README for the ColabDesign install, which is a git "
            "checkout rather than a PyPI release.", file=sys.stderr)
        return 2

    axes, motif_weights, targets = _resolve(args)
    return run_sample(args, axes, motif_weights, targets)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nudgempnn",
        description="Write a developability bias for ProteinMPNN. The weights "
                    "are stock ProteinMPNN and nothing is retrained.")
    parser.add_argument("--version", action="version",
                        version=f"nudgeMPNN {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("bias", help="write a bias file from a backbone")
    _add_common(p)
    p.add_argument("--format", choices=("proteinmpnn", "colabdesign"),
                   default="proteinmpnn",
                   help="proteinmpnn writes the [L, 21] JSON Lines file for "
                        "--bias_by_res_jsonl; colabdesign writes a [L, 20] .npy")
    p.add_argument("--out", required=True, help="where to write it")
    p.add_argument("--name", default=None,
                   help="the structure key in the JSON Lines file. Default: the "
                        "pdb filename without its extension, which is what "
                        "ProteinMPNN uses")
    p.add_argument("--report", default=None,
                   help="also write a per-residue TSV explaining the matrix")
    p.set_defaults(func=cmd_bias)

    p = sub.add_parser("terms", help="what the four terms are")
    p.set_defaults(func=cmd_terms)

    p = sub.add_parser("score", help="measure the four quantities on a sequence")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--seq", help="an amino-acid sequence")
    group.add_argument("--pdb", help="read the sequence out of a PDB instead")
    p.add_argument("--chain", default=None, help="which chain of the PDB")
    p.add_argument("--ph", type=float, default=MEASURED_CHARGE_PH)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser(
        "sample", help="run ProteinMPNN with all four terms (needs the sampler)")
    _add_common(p)
    p.add_argument("--num", type=int, default=8, help="sequences to sample")
    p.add_argument("--temperature", type=float, default=0.1,
                   help="ProteinMPNN sampling temperature")
    p.add_argument("--seed", type=int, default=0,
                   help="RNG seed, used for the nudged and the control "
                        "decode alike so the two differ only by the "
                        "bias; the default of 0 makes a run repeatable")
    p.add_argument("--out", default=None, help="write a FASTA here")
    p.add_argument("--control", action="store_true",
                   help="also sample with every term off, as a comparison")
    p.add_argument("--rm-aa", default=None,
                   help="amino acids ProteinMPNN may not use, e.g. C. Passed "
                        "to prep_inputs, which writes them into the same bias "
                        "matrix at -1e6")
    p.set_defaults(func=cmd_sample)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
