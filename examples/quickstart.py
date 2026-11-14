"""The whole of Tier 1, in one file.

    python examples/quickstart.py path/to/design.pdb B

Writes ``bias_by_res.jsonl`` for official ProteinMPNN and ``bias.npy`` for
ColabDesign, and prints what the bias does.
"""

import sys

from nudgempnn import (axes_for_terms, bias_from_pdb, describe, sequence_report,
                       write_colabdesign, write_proteinmpnn)


def main(pdb: str, design_chain: str) -> int:
    # The two terms that can be a fixed matrix, at the weights they were
    # validated at: 3.0 logit units each.
    axes = axes_for_terms(["hyd", "ox"])
    print("terms:", describe(axes))

    result = bias_from_pdb(pdb, design_chain, axes)
    print(result.structure.report())
    print(result.summary())

    write_proteinmpnn("bias_by_res.jsonl", result)
    write_colabdesign("bias.npy", result)
    print("\nwrote bias_by_res.jsonl (for --bias_by_res_jsonl) and bias.npy "
          "(for ColabDesign's bias input)")

    print("\nthe chain as it arrived:")
    for key, value in sequence_report(result.sequence).items():
        print(f"  {key}: {value}")
    print("\nRun the same report on the designs ProteinMPNN returns, and "
          "compare\nagainst an equal-budget unbiased draw -- never against one "
          "sequence.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
