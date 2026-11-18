"""ESM-2 scoring: the ``[L, 20]`` log-probability profile.

Ported from ``src/design/esm_loss.py`` in the engine this package was extracted
from, with the hallucination-side loss (``soft_pll`` and its ColabDesign
registration) left behind. What survives is the scoring path the loss was built
on, so the two cannot disagree about what ESM-2 said.

One thing changes in the move. In the engine the amino-acid order came from
``colabdesign.af.alphabet.residue_constants.restypes``, with a hard-coded
fallback for environments where ColabDesign is absent. Here it comes from
:data:`nudgempnn.alphabet.RESTYPES`, which is the same 20 letters in the same
AlphaFold order (``ARNDCQEGHILKMFPSTWYV``) pinned as a literal and asserted by
``tests/test_alphabet.py``. The ESM path therefore needs no ColabDesign at all
-- only jax and the converted weights.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..alphabet import RESTYPES

# jax and .model (which imports jax at module scope) are imported inside the
# functions. Importing this module must stay numpy-only, so that
# ``nudgempnn.esm.esm_axis`` can hand back a well-formed weight-0 axis -- and
# the tests can check the parts that are arithmetic -- in an install that has
# no jax.

#: Modes that yield a value at every position, so a complete profile.
PROFILE_MODES = ("masked_full", "unmasked")


def aa20_to_esm_matrix() -> np.ndarray:
    """``[20, V]`` one-hot map from the 20 amino acids to the ESM-2 vocabulary.

    This package works in :data:`nudgempnn.alphabet.RESTYPES` order
    (``ARNDCQEGHILKMFPSTWYV``); ESM-2 uses its own 33-token vocabulary in a
    completely different order. Getting this mapping wrong silently scores the
    wrong residues -- the same failure mode as the ProteinMPNN/AlphaFold
    permutation in :mod:`nudgempnn.alphabet` -- so it is built from the two
    canonical tables rather than hard-coded.
    """
    from .vocab import ESM2_TOK_TO_IDX, VOCAB_SIZE

    mat = np.zeros((len(RESTYPES), VOCAB_SIZE), dtype=np.float32)
    for i, aa in enumerate(RESTYPES):
        if aa not in ESM2_TOK_TO_IDX:
            raise ValueError(f"amino acid {aa!r} missing from the ESM-2 vocabulary")
        mat[i, ESM2_TOK_TO_IDX[aa]] = 1.0
    return mat


def position_logprobs(
    params: dict[str, Any],
    soft_aa: "Any",
    num_heads: int,
    mode: str = "masked_full",
    aa_map: "Any" = None,
    remat: bool = False,
) -> "Any":
    """``[L, 20]`` log-probability of each amino acid at each position.

    In ``masked_full`` mode entry ``[i, a]`` is
    ``log p(a at i | sequence with position i masked)`` -- the masked-marginal
    estimate, which is the procedure the retrospective PLL harness uses. That
    costs ``L`` forward passes.

    ``unmasked`` is one forward pass with nothing masked; the model can read
    each answer off its own input, so the profile is sharper than it should be
    but costs one pass instead of ``L``. ``masked_subset``, which the engine's
    loss accepts, scores a random subset of positions and leaves the rest
    unmasked: a fine loss estimator and not a complete profile, so it is
    rejected here.
    """
    import jax
    import jax.numpy as jnp

    from .model import add_bos_eos, esm2_forward

    if aa_map is None:
        aa_map = jnp.asarray(aa20_to_esm_matrix())

    L = soft_aa.shape[0]
    tokens = add_bos_eos((soft_aa @ aa_map)[None])
    aa_cols = jnp.argmax(aa_map, axis=-1)

    def logprobs(mask_core: jnp.ndarray | None) -> jnp.ndarray:
        if mask_core is None:
            mask_full = None
        else:
            mask_full = jnp.concatenate(
                [jnp.zeros((1,)), mask_core, jnp.zeros((1,))])[None]
        logits = esm2_forward(params, tokens, num_heads,
                              mask_positions=mask_full, remat=remat)
        logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)[0, 1:L + 1]
        return logp[:, aa_cols]                                      # [L, 20]

    if mode == "unmasked":
        return logprobs(None)

    if mode == "masked_full":
        eye = jnp.eye(L, dtype=jnp.float32)

        def one(mask_row):
            return (logprobs(mask_row) * mask_row[:, None]).sum(0)   # [20]

        return jax.lax.map(one, eye)

    raise ValueError(
        f"position_logprobs supports {PROFILE_MODES}; got {mode!r}. "
        "'masked_subset' scores only a random subset of positions and cannot "
        "produce a complete profile.")
