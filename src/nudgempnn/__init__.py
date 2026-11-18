"""nudgeMPNN — a developability bias for ProteinMPNN.

ProteinMPNN is unmodified and unretrained. Nothing here is a weight file: the
bias is computed from the backbone coordinates and added to the model's output
logits, so what this package produces is a file ProteinMPNN already knows how to
read, or a matrix you add to ColabDesign's ``bias`` input.

Two tiers, and the split is forced by the method rather than chosen.

**Tier 1, the drop-in.** Surface hydrophobicity and oxidation-prone exposed
methionine and tryptophan are single-residue properties, so they export as a
``[L, 21]`` additive logit matrix. Official ProteinMPNN already accepts exactly
that through ``--bias_by_res_jsonl``. No code change in the consumer, and this
tier installs with numpy alone.

**Tier 2, the patched sampler.** The net-charge band is a running total over the
sequence being decoded, and a liability motif depends on what lands at the
neighbouring position. Neither exists before decoding starts, so neither can be
a matrix fixed in advance. Both run inside a patched decode loop, behind
``pip install 'nudgeMPNN[sampler]'``.

Be aware of what that split costs. The best measured two-term combination is
surface hydrophobicity plus liability motifs — one term from each tier.

**Tier 3, ESM-2 naturalness.** ``esm`` is a per-position preference read off a
650M-parameter language model, so it needs jax and a converted checkpoint:
``pip install 'nudgeMPNN[esm]'``. It is a ``"profile"``-mode axis, fixed before
decoding starts like Tier 1, and it carries no measured weight because it was
not in the screen the other four terms were scored on. :mod:`nudgempnn.esm` is
**not imported here** — importing this package must not pull in jax — so reach
for it explicitly, or ask ``axes_for_terms`` for the ``"esm"`` term.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .alphabet import (AF_ALPHABET, AF_TO_MPNN, MPNN_ALPHABET, MPNN_TO_AF,
                       RESTYPES, af_to_mpnn, mpnn_to_af, residue_indicator)
from .axes import (EXPORTABLE_TERMS, MEASURED_CHARGE_BAND, MEASURED_CHARGE_PH,
                   MEASURED_CHARGE_SCALE, MEASURED_WEIGHTS, PROFILE_TERMS,
                   SAMPLER_TERMS, STATIC_TERMS, TERMS, BiasAxis,
                   axes_for_terms, build_bias_matrix, describe,
                   is_running_band, term_axis)
from .band import band_logit_bias, build_band_arrays, running_aggregate
from .bias import (BiasResult, band_specs, bias_from_pdb, bias_from_structure,
                   mask_weights_for_chain, sequence_report)
from .export import (proteinmpnn_entry, write_colabdesign, write_proteinmpnn,
                     write_report)
from .geometry import (exposure_weight, interface_weight, position_weights,
                       sidechain_neighbour_burial, virtual_cb)
from .motifs import (LIABILITY_MOTIFS, MEASURED_MOTIF_WEIGHT, Motif,
                     MotifMember, build_motif_arrays, count_motifs,
                     measured_motif_weights, motif_logit_bias, motif_names,
                     resolve_motifs)
from .properties import (aggregate_value, aggregate_vector, apolar_vector,
                         charge_vector, isoelectric_point, mask_vector,
                         net_charge, oxidation_vector, property_vector,
                         residue_counts)
from .structure import Chain, Residue, Structure, one_hot, read_pdb

__all__ = [
    "AF_ALPHABET", "AF_TO_MPNN", "EXPORTABLE_TERMS", "MPNN_ALPHABET",
    "MPNN_TO_AF", "PROFILE_TERMS", "RESTYPES",
    "BiasAxis", "BiasResult", "Chain", "LIABILITY_MOTIFS",
    "MEASURED_CHARGE_BAND", "MEASURED_CHARGE_PH", "MEASURED_CHARGE_SCALE",
    "MEASURED_MOTIF_WEIGHT", "MEASURED_WEIGHTS", "Motif", "MotifMember",
    "Residue", "SAMPLER_TERMS", "STATIC_TERMS", "Structure", "TERMS",
    "__version__", "af_to_mpnn", "aggregate_value", "aggregate_vector",
    "apolar_vector", "axes_for_terms", "band_logit_bias", "band_specs",
    "bias_from_pdb", "bias_from_structure", "build_band_arrays",
    "build_bias_matrix", "build_motif_arrays", "charge_vector", "count_motifs",
    "describe", "exposure_weight", "interface_weight", "is_running_band",
    "isoelectric_point", "mask_vector", "mask_weights_for_chain",
    "measured_motif_weights", "motif_logit_bias", "motif_names", "mpnn_to_af",
    "net_charge", "one_hot", "oxidation_vector", "position_weights",
    "property_vector", "proteinmpnn_entry", "read_pdb", "residue_counts",
    "residue_indicator", "resolve_motifs", "running_aggregate",
    "sequence_report", "sidechain_neighbour_burial", "term_axis", "virtual_cb",
    "write_colabdesign", "write_proteinmpnn", "write_report",
]
