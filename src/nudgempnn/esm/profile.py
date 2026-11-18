"""ESM-2 naturalness as a per-position ProteinMPNN bias.

Why this is awkward, and what was chosen
----------------------------------------
ESM-2 scores a **whole sequence**. ProteinMPNN's bias input is a **per-position
``[L, 20]`` matrix** added to the decoder logits. Turning the first into the
second needs one of two things, and they cost very differently.

**A context-aware form**, reading the partially decoded sequence out of the
decode-loop carry, the way :mod:`nudgempnn.motifs` does. It is the right
object: at every decode step it would ask ESM-2 what belongs at this position
given what ProteinMPNN has placed so far. It is also unaffordable. ProteinMPNN
decodes one position per step in a random order, so the bias would need one
ESM-2-650M forward pass per position per sampled sequence, inside the scan, on
the same device as the sampler. At L = 80 and 20 sequences that is 1600 forward
passes of a 650M transformer per backbone, against 1 for the whole MPNN sample.

**A precomputed per-position preference**, which is what this module
implements. Before sampling, ESM-2 is run once over the sequence the backbone
arrives with -- the one ProteinMPNN is about to redesign -- in masked-marginal
mode: position ``i`` is masked, the model predicts it from the rest, and the
resulting ``log p(a | context)`` becomes column ``a`` of row ``i``. That is
``L`` forward passes once per backbone, not per sampled sequence.

This is a ``"profile"``-mode :class:`nudgempnn.axes.BiasAxis`, the one mode the
package ships no source for, because a profile is whatever the caller knows:
a PSSM, a language model, a hand-built preference. This is one such source.

What the precomputed form does not capture
------------------------------------------
Stated plainly, because a null result is a likely outcome and it should be
readable:

* **The conditioning context is wrong by construction.** The profile is
  conditioned on the sequence the backbone arrived with. ProteinMPNN changes a
  median 63.4% of residues, so by the end of decoding most of the context the
  profile assumed is gone. The bias is a *marginal* preference held fixed while
  the sequence moves out from under it.
* **No epistasis.** A masked-marginal profile is 20 independent numbers per
  position. It cannot express "R here only if D is there", which is most of
  what a language model knows about a fold.
* **No motifs, and no length- or terminus-dependent effects** beyond what the
  single conditioning pass happened to see. For motifs use ``mot``, which is
  context-aware by construction.
* **It is not iterated.** Recomputing the profile on the sampled sequence and
  resampling would close some of the gap; it is not done here, and no claim is
  made about what it would buy.

Consequently a positive result means the bias raised PLL, and a null means the
*marginal, fixed-context* form of ESM-2 preference did not move it. Neither
licenses a statement about naturalness terms in general.

Unlike ``hyd``, ``ox``, ``chg`` and ``mot``, this term carries **no measured
weight**: it was never run through the 624-backbone screen those four were
scored on. :data:`nudgempnn.axes.MEASURED_WEIGHTS` therefore has no entry for
it and a weight must be passed explicitly.
"""

from __future__ import annotations

import os

import numpy as np

from ..alphabet import RESTYPES
from ..axes import BiasAxis
from .scoring import PROFILE_MODES

#: Floor on the centred log-probability, in logit units. ESM-2 assigns some
#: residues log-probabilities near -20; scaled by a weight of a few, that would
#: outvote every other axis and start to compete with ``omit_AAs`` at -1e6.
#: Clipping keeps the axis a nudge.
LOGP_FLOOR = -8.0

#: The default model. The weights are converted once; see
#: :mod:`nudgempnn.esm.convert`.
DEFAULT_MODEL = "esm2_t33_650M_UR50D"

_PROFILE_CACHE: dict[str, object] = {}


def onehot(seq: str) -> np.ndarray:
    """``[L, 20]`` one-hot in AlphaFold amino-acid order.

    Stricter than :func:`nudgempnn.structure.one_hot`, which maps a
    non-standard residue to an all-zero row. That is right for reading a
    composition off the incoming sequence -- the residue simply does not count
    -- and wrong here: an all-zero row becomes an all-zero soft token, which is
    not any residue ESM-2 knows and is not the mask token either, so the model
    would score a position that does not exist. Raise instead.
    """
    idx = {a: i for i, a in enumerate(RESTYPES)}
    out = np.zeros((len(seq), 20), dtype=np.float32)
    for i, aa in enumerate(seq.upper()):
        if aa not in idx:
            raise ValueError(
                f"{aa!r} at position {i} is not one of the 20 amino acids; "
                "ESM-2 has no soft token for it")
        out[i, idx[aa]] = 1.0
    return out


def centre(logp: np.ndarray, floor: float = LOGP_FLOOR) -> np.ndarray:
    """Per-position mean-centred, floored log-probabilities. ``[L, 20]``.

    Centring is cosmetic to the sampler -- a per-position constant cancels in
    the softmax -- and not cosmetic to a reader of the matrix or to the
    ``describe`` line, so it is done before the floor rather than after.
    """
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
    """``[L, 20]`` centred ESM-2 log-probability profile for one sequence.

    ``L`` forward passes in ``masked_full`` mode, one in ``unmasked``. Called
    once per backbone, before ProteinMPNN samples. Needs jax and the converted
    weights: ``pip install 'nudgeMPNN[esm]'``.
    """
    if mode not in PROFILE_MODES:
        raise ValueError(f"mode must be one of {PROFILE_MODES}, got {mode!r}")

    import jax.numpy as jnp

    from .vocab import ESM2_CONFIGS
    from .scoring import position_logprobs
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
    """The ESM-2 profile axis, inert at weight 0.

    Args:
        sequence: the designed chain's sequence as the backbone arrives with
            it. ``None`` returns an axis at weight 0, so a caller that has no
            sequence yet still gets a well-formed axis list, and **no forward
            pass is run** -- which is also what a weight of 0 buys. Ignored if
            ``profile`` is given.
        weight: logit units. No measured default: ESM-2 was not in the screen
            the other four terms were scored on, so the caller states it.
        mask: default ``"all"``. The other axes default to a non-interface mask
            because their properties are wanted at the interface and unwanted
            elsewhere; naturalness has no such asymmetry, the endpoint is PLL
            over the whole chain, and masking a third of the positions would
            cap the effect for no stated reason.
        profile: a precomputed ``[L, 20]`` centred profile, to reuse one across
            several samples of the same backbone instead of recomputing it.

    ``$NUDGEMPNN_ESM2_DIR`` is used when ``weights_dir`` is None.
    """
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
