"""Burial, surface exposure and interface contact from backbone coordinates.

A numpy port of the five functions the bias masks need. The original is a JAX
module inside PartialCraft, where the same quantities also carry a gradient for
the hallucination loss. Nothing here needs a gradient, so numpy alone is enough
and the package installs without JAX, ColabDesign, PyRosetta or a GPU.

What is being reproduced
------------------------
Rosetta's ``LayerSelector`` decides whether a residue is surface, boundary or
core. The important detail is that it defaults to **sidechain-neighbour
counting, not SASA**:

    for residue i, with unit vector u_i along CA_i -> CB_i:
        burial_i = sum over j != i of  dist_factor(i,j) * angle_factor(i,j)

        dist_factor  = 1 / (1 + exp( DIST_EXPONENT * (|CA_i - CB_j| - DIST_MIDPOINT) ))
        angle_factor = ((cos t + 0.5) / 1.5)^2   if cos t > -0.5 else 0
                       where cos t = u_i . unit(CB_j - CA_i)

    surface  <=>  burial < SURFACE_CUTOFF          (Rosetta default 2.0)

The surface test is softened into a sigmoid rather than a step, so a residue
sitting near the cutoff is half-weighted instead of flipping. At
``temperature = 0`` it is Rosetta's hard test again.

Glycine has no CB. Rosetta builds a virtual one from the backbone; the same
construction is used here for **every** residue, so none of this depends on
side chains having been placed.
"""

from __future__ import annotations

import numpy as np

# --- Rosetta LayerSelector sidechain-neighbour defaults ---------------------
DIST_MIDPOINT = 9.0
DIST_EXPONENT = 1.0
ANGLE_SHIFT = 0.5
ANGLE_EXPONENT = 2.0

#: Burial below this counts as surface. Rosetta's LayerSelector default.
SURFACE_CUTOFF = 2.0

#: Burial above this counts as core. Rosetta's LayerSelector default.
CORE_CUTOFF = 5.2

#: Soft cross-chain contact cutoff (Angstrom, CB-CB) for interface detection.
INTERFACE_CUTOFF = 8.0
INTERFACE_TEMP = 1.0

#: Softness of the surface-membership sigmoid, in burial-count units.
MASK_TEMPERATURE = 0.25


def sigmoid(x) -> np.ndarray:
    """Logistic function, written so a large argument cannot overflow.

    ``0.5 * (1 + tanh(x / 2))`` is algebraically the logistic function and
    ``tanh`` saturates instead of overflowing, so this returns 1.0 and 0.0 at
    the extremes rather than raising a warning and returning ``nan``.
    """
    return (0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=np.float64)))).astype(
        np.float32)


def virtual_cb(n, ca, c) -> np.ndarray:
    """Idealised CB from backbone N, CA, C — the standard construction.

    Used for every residue rather than only glycine, so nothing depends on
    predicted side-chain placement.
    """
    n = np.asarray(n, dtype=np.float64)
    ca = np.asarray(ca, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    b = ca - n
    cc = c - ca
    a = np.cross(b, cc)
    return (-0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca).astype(
        np.float32)


def sidechain_neighbour_burial(n, ca, c, mask=None) -> np.ndarray:
    """Rosetta sidechain-neighbour burial count per residue. ``[L]``.

    Args:
        n, ca, c: ``[L, 3]`` backbone coordinates.
        mask: optional ``[L]`` in {0, 1}. A masked residue neither counts
            towards anyone's burial nor receives one, which is how a residue
            with incomplete backbone is kept from corrupting its neighbours.
    """
    ca = np.asarray(ca, dtype=np.float64)
    cb = np.asarray(virtual_cb(n, ca, c), dtype=np.float64)
    L = ca.shape[0]

    u = cb - ca
    u = u / (np.linalg.norm(u, axis=-1, keepdims=True) + 1e-8)       # [L, 3]

    # vector from CA_i to CB_j, for every pair
    v = cb[None, :, :] - ca[:, None, :]                              # [L, L, 3]
    d = np.linalg.norm(v, axis=-1)                                   # [L, L]
    v_hat = v / (d[..., None] + 1e-8)

    dist_factor = sigmoid(-DIST_EXPONENT * (d - DIST_MIDPOINT))

    cos_t = np.einsum("id,ijd->ij", u, v_hat)
    angle_factor = np.where(
        cos_t > -ANGLE_SHIFT,
        ((cos_t + ANGLE_SHIFT) / (1.0 + ANGLE_SHIFT)) ** ANGLE_EXPONENT,
        0.0,
    )

    w = dist_factor * angle_factor
    w = w * (1.0 - np.eye(L))                                        # exclude self
    if mask is not None:
        mask = np.asarray(mask, dtype=np.float64)
        w = w * mask[None, :] * mask[:, None]
    return w.sum(-1).astype(np.float32)


def interface_weight(
    cb_binder,
    cb_target,
    cutoff: float = INTERFACE_CUTOFF,
    temp: float = INTERFACE_TEMP,
    target_mask=None,
) -> np.ndarray:
    """Soft probability that each designed residue contacts the target. ``[L_b]``.

    ``1 - prod_j (1 - p_ij)`` over target residues j, i.e. "contacts at least
    one target residue". Smooth in the coordinates, so a term can be masked
    without introducing a hard boundary.
    """
    cb_binder = np.asarray(cb_binder, dtype=np.float64)
    cb_target = np.asarray(cb_target, dtype=np.float64)
    if cb_target.shape[0] == 0:
        return np.zeros(cb_binder.shape[0], dtype=np.float32)
    d = np.linalg.norm(cb_binder[:, None, :] - cb_target[None, :, :], axis=-1)
    p = sigmoid((cutoff - d) / temp).astype(np.float64)
    if target_mask is not None:
        p = p * np.asarray(target_mask, dtype=np.float64)[None, :]
    return (1.0 - np.prod(1.0 - p, axis=1)).astype(np.float32)


def exposure_weight(
    burial,
    surface_cutoff: float = SURFACE_CUTOFF,
    temperature: float = 0.5,
) -> np.ndarray:
    """Soft surface membership from a burial count. ``[L]`` in [0, 1].

    1 when the residue is well below the cutoff, 0 when well above it.
    ``temperature`` 0 or below is Rosetta's hard ``burial < surface_cutoff``
    test.
    """
    burial = np.asarray(burial, dtype=np.float64)
    if temperature <= 0.0:
        return (burial < surface_cutoff).astype(np.float32)
    return sigmoid((surface_cutoff - burial) / temperature)


def position_weights(
    n,
    ca,
    c,
    n_t=None,
    ca_t=None,
    c_t=None,
    temperature: float = 0.5,
    surface_cutoff: float = SURFACE_CUTOFF,
    interface_cutoff: float = INTERFACE_CUTOFF,
    mask=None,
    target_mask=None,
) -> dict[str, np.ndarray]:
    """Burial, exposure and interface membership per designed residue.

    The single place these three are derived from a backbone, so the masks a
    bias applies cannot drift from the ones the method was measured with.

    Args:
        n, ca, c: ``[L_b, 3]`` backbone of the **designed chain alone**.
            Rosetta splits the pose by chain before selecting layers, so
            including the target would count every interface residue as buried.
        n_t, ca_t, c_t: ``[L_t, 3]`` target backbone, or ``None`` for a monomer.
            Used only to locate the interface.
        mask: optional ``[L_b]`` in {0, 1}, residues with usable backbone.
        target_mask: optional ``[L_t]`` in {0, 1}.

    Returns:
        ``burial`` sidechain-neighbour count, ``exposure`` soft surface
        membership, ``interface`` soft cross-chain contact probability (all
        zeros when no target is given).
    """
    burial = sidechain_neighbour_burial(n, ca, c, mask=mask)
    exposure = exposure_weight(burial, surface_cutoff, temperature)
    if ca_t is None or np.asarray(ca_t).shape[0] == 0:
        interface = np.zeros_like(burial)
    else:
        interface = interface_weight(
            virtual_cb(n, ca, c),
            virtual_cb(n_t, ca_t, c_t),
            cutoff=interface_cutoff,
            target_mask=target_mask,
        )
    if mask is not None:
        mask = np.asarray(mask, dtype=np.float32)
        exposure = exposure * mask
        interface = interface * mask
    return {"burial": burial, "exposure": exposure, "interface": interface}
