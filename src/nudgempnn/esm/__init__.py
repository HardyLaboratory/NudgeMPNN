"""ESM-2 naturalness as a ProteinMPNN logit bias -- the third tier.

Needs a 650M-parameter transformer and its weights, so it is its own extra::

    pip install 'nudgeMPNN[esm]'
    python -m nudgempnn.esm.convert --model esm2_t33_650M_UR50D --out-dir DIR

torch and fair-esm are needed for that conversion only, not at bias time.
"""

from __future__ import annotations

from .profile import (DEFAULT_MODEL, LOGP_FLOOR, centre, esm_axis, esm_profile,
                      onehot)
from .scoring import PROFILE_MODES, aa20_to_esm_matrix, position_logprobs

__all__ = [
    "DEFAULT_MODEL", "LOGP_FLOOR", "PROFILE_MODES", "aa20_to_esm_matrix",
    "centre", "esm_axis", "esm_profile", "onehot", "position_logprobs",
]
