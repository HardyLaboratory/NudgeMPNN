"""ESM-2 naturalness as a ProteinMPNN logit bias -- the third tier.

``hyd`` and ``ox`` are a matrix built from backbone geometry and install with
numpy alone. ``chg`` and ``mot`` need the patched decode loop. This term needs
something neither of those does: **a 650M-parameter transformer and its
weights**. It is therefore its own extra rather than part of either tier.

    pip install 'nudgeMPNN[esm]'          # jax
    python -m nudgempnn.esm.convert --model esm2_t33_650M_UR50D \\
        --out-dir ~/.cache/nudgempnn/esm2

The converter needs ``torch`` and ``fair-esm``, once, to read the published
checkpoint; nothing at bias time does. Expect roughly 2.6 GB of float32 weights
for the 650M model.

Nothing here is retrained and ProteinMPNN is still untouched: ESM-2 is used
only to score what belongs where, and the result is added to ProteinMPNN's
logits like every other term. The profile is a masked-marginal estimate over
the sequence the backbone arrives with -- read
:mod:`nudgempnn.esm.profile` for what that does and does not capture before
reading a result off it.
"""

from __future__ import annotations

from .profile import (DEFAULT_MODEL, LOGP_FLOOR, centre, esm_axis, esm_profile,
                      onehot)
from .scoring import PROFILE_MODES, aa20_to_esm_matrix, position_logprobs

__all__ = [
    "DEFAULT_MODEL", "LOGP_FLOOR", "PROFILE_MODES", "aa20_to_esm_matrix",
    "centre", "esm_axis", "esm_profile", "onehot", "position_logprobs",
]
