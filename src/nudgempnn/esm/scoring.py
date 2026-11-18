"""ESM-2 scoring: the ``[L, 20]`` log-probability profile.

Ported from the engine's ``esm_loss.py``, keeping the scoring path. jax and
:mod:`nudgempnn.esm.model` are imported inside the functions, so importing this
module stays numpy-only.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..alphabet import RESTYPES

#: Modes that yield a value at every position, so a complete profile.
PROFILE_MODES = ("masked_full", "unmasked")


def aa20_to_esm_matrix() -> np.ndarray:
    """``[20, V]`` one-hot map to the ESM-2 vocabulary. Built from the canonical
    tables, never hard-coded: a wrong row silently scores the wrong residue."""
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
    ``masked_full`` is the masked-marginal estimate at ``L`` forward passes."""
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
        f"position_logprobs supports {PROFILE_MODES}; got {mode!r}")
