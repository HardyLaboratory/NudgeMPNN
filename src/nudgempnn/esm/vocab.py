"""The ESM-2 model zoo and vocabulary -- plain data, no jax.

Split out of :mod:`nudgempnn.esm.model` so that the amino-acid-to-token
mapping in :func:`nudgempnn.esm.scoring.aa20_to_esm_matrix` -- and the test
that pins it -- can be built in an install with no jax. The permutation is the
one thing here that fails silently: a wrong row scores the wrong residue and
nothing downstream can tell. It is tested the way the ProteinMPNN/AlphaFold
permutation is tested, which means it has to be importable on its own.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------

#: Architecture hyper-parameters for the ESM-2 checkpoints, keyed by the
#: upstream ``fair-esm`` name. ``ffn_embed_dim`` is always ``4 * embed_dim``.
ESM2_CONFIGS: dict[str, dict[str, int]] = {
    "esm2_t6_8M_UR50D": {"num_layers": 6, "embed_dim": 320, "attention_heads": 20},
    "esm2_t12_35M_UR50D": {"num_layers": 12, "embed_dim": 480, "attention_heads": 20},
    "esm2_t30_150M_UR50D": {"num_layers": 30, "embed_dim": 640, "attention_heads": 20},
    "esm2_t33_650M_UR50D": {"num_layers": 33, "embed_dim": 1280, "attention_heads": 20},
    "esm2_t36_3B_UR50D": {"num_layers": 36, "embed_dim": 2560, "attention_heads": 40},
}

#: Approximate float32 parameter footprint, for sizing decisions and for the
#: warning emitted when a large checkpoint is loaded next to AF2-multimer.
ESM2_PARAM_BYTES_F32: dict[str, int] = {
    "esm2_t6_8M_UR50D": 31_000_000,
    "esm2_t12_35M_UR50D": 136_000_000,
    "esm2_t30_150M_UR50D": 596_000_000,
    "esm2_t33_650M_UR50D": 2_610_000_000,
    "esm2_t36_3B_UR50D": 11_400_000_000,
}

#: The ESM-1b/ESM-2 vocabulary, in index order. Reproduced here so the loss can
#: be built without importing ``esm``; the converter writes the alphabet it
#: actually saw into the sidecar JSON and the loader cross-checks it against
#: this list, so drift in upstream fair-esm fails loudly instead of silently
#: mis-mapping amino acids.
ESM2_TOKS = [
    "<cls>", "<pad>", "<eos>", "<unk>",
    "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K",
    "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z",
    "O", ".", "-", "<null_1>", "<mask>",
]

ESM2_TOK_TO_IDX = {t: i for i, t in enumerate(ESM2_TOKS)}

CLS_IDX = ESM2_TOK_TO_IDX["<cls>"]
PAD_IDX = ESM2_TOK_TO_IDX["<pad>"]
EOS_IDX = ESM2_TOK_TO_IDX["<eos>"]
MASK_IDX = ESM2_TOK_TO_IDX["<mask>"]
VOCAB_SIZE = len(ESM2_TOKS)
