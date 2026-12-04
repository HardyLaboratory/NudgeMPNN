"""ESM-2 naturalness as a per-position ProteinMPNN bias.

A masked-marginal profile over the sequence the backbone arrives with. Measured
at 0.3 logit units; the README has its limits.
"""

from __future__ import annotations

import os

import numpy as np

from ..alphabet import RESTYPES
from ..axes import BiasAxis
from .scoring import PROFILE_MODES

#: Floor on the centred log-probability. ESM-2 reaches about -20, which scaled
#: by a weight of a few would outvote every other axis.
LOGP_FLOOR = -8.0

DEFAULT_MODEL = "esm2_t33_650M_UR50D"

_PROFILE_CACHE: dict[str, object] = {}


def onehot(seq: str) -> np.ndarray:
    """``[L, 20]`` one-hot in AlphaFold order. Stricter than
    :func:`nudgempnn.structure.one_hot`: an all-zero row is not a token."""
    idx = {a: i for i, a in enumerate(RESTYPES)}
    out = np.zeros((len(seq), 20), dtype=np.float32)
    for i, aa in enumerate(seq.upper()):
        if aa not in idx:
            raise ValueError(
                f"{aa!r} at position {i} is not one of the 20 amino acids")
        out[i, idx[aa]] = 1.0
    return out


def centre(logp: np.ndarray, floor: float = LOGP_FLOOR) -> np.ndarray:
    """Per-position mean-centred, then floored. ``[L, 20]``."""
    x = np.asarray(logp, dtype=np.float32)
    return np.maximum(x - x.mean(axis=-1, keepdims=True), floor)


def esm_profile(
    sequence: str,
    model_name: str = DEFAULT_MODEL,
    weights_dir: str | None = None,
    dtype: str = "float32",
    mode: str = "masked_full",
    floor: float = LOGP_FLOOR,
    remat: bool = True,
) -> np.ndarray:
    """``[L, 20]`` centred log-probability profile. ``L`` forward passes in
    ``masked_full`` mode, one in ``unmasked``."""
    if mode not in PROFILE_MODES:
        raise ValueError(f"mode must be one of {PROFILE_MODES}, got {mode!r}")

    import jax.numpy as jnp

    from .scoring import position_logprobs
    from .vocab import ESM2_CONFIGS
    from .weights import load_esm2_params

    if model_name not in ESM2_CONFIGS:
        raise ValueError(
            f"unknown esm model {model_name!r}; known: {sorted(ESM2_CONFIGS)}")

    tag = f"{model_name}|{dtype}|{weights_dir or ''}"
    params = _PROFILE_CACHE.get(tag)
    if params is None:
        params = load_esm2_params(model_name, weights_dir=weights_dir, dtype=dtype)
        _PROFILE_CACHE[tag] = params

    logp = position_logprobs(
        params, jnp.asarray(onehot(sequence)),
        ESM2_CONFIGS[model_name]["attention_heads"],
        mode=mode, remat=remat)
    return centre(np.asarray(logp), floor)


def esm_axis(
    sequence: str | None,
    weight: float = 0.0,
    mask: str = "all",
    model_name: str = DEFAULT_MODEL,
    weights_dir: str | None = None,
    dtype: str = "float32",
    mode: str = "masked_full",
    floor: float = LOGP_FLOOR,
    profile: np.ndarray | None = None,
) -> BiasAxis:
    """The profile axis, inert at weight 0 and then running no model.
    ``$NUDGEMPNN_ESM2_DIR`` is used when ``weights_dir`` is None."""
    if not weight or (sequence is None and profile is None):
        return BiasAxis(mode="profile", weight=0.0, mask=mask, label="esm")

    if profile is None:
        profile = esm_profile(
            sequence,
            model_name=model_name,
            weights_dir=weights_dir or os.environ.get("NUDGEMPNN_ESM2_DIR"),
            dtype=dtype,
            mode=mode,
            floor=floor,
        )
    return BiasAxis(mode="profile", weight=float(weight), mask=mask,
                    profile=np.asarray(profile, dtype=np.float32), label="esm")
