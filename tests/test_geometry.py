"""The numpy port against the JAX original, and against Rosetta's definition.

The port is the only genuinely new code in the package, so it is checked two
ways: term by term against a JAX transcription of the original (skipped when
JAX is not installed), and against what the quantities are supposed to mean.
"""

import numpy as np
import pytest

from nudgempnn.geometry import (SURFACE_CUTOFF, exposure_weight,
                                interface_weight, position_weights,
                                sidechain_neighbour_burial, sigmoid,
                                virtual_cb)

#: Real backbone geometry: N-CA 1.458 A, CA-C 1.525 A, N-CA-C 111.2 degrees.
#: With these the virtual CB comes out at a real 1.53 A from CA.
N_OFFSET = np.array([1.458, 0.0, 0.0])
C_OFFSET = np.array([-0.551, 1.422, 0.0])


def helix(n_res, start=(0.0, 0.0, 0.0), rise=1.5, radius=2.3, turn=100.0):
    """An ideal alpha helix's N, CA, C, with real local bond geometry."""
    out = {"n": [], "ca": [], "c": []}
    for i in range(n_res):
        angle = np.deg2rad(turn * i)
        base = np.array([radius * np.cos(angle), radius * np.sin(angle),
                         rise * i]) + np.asarray(start)
        out["ca"].append(base)
        out["n"].append(base + N_OFFSET)
        out["c"].append(base + C_OFFSET)
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def sphere(n_res, radius=12.0, seed=0):
    """Points on and inside a sphere: a blob with a real core and surface."""
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(n_res, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    scale = radius * rng.uniform(0.0, 1.0, size=(n_res, 1)) ** (1.0 / 3.0)
    ca = (pts * scale).astype(np.float32)
    return {"ca": ca,
            "n": (ca + N_OFFSET.astype(np.float32)),
            "c": (ca + C_OFFSET.astype(np.float32))}


# --- what the quantities mean ------------------------------------------------

def test_sigmoid_saturates_instead_of_overflowing():
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert sigmoid(1000.0) == pytest.approx(1.0)
    assert sigmoid(-1000.0) == pytest.approx(0.0)
    assert sigmoid(np.inf) == pytest.approx(1.0)
    assert sigmoid(-np.inf) == pytest.approx(0.0)
    x = np.linspace(-40, 40, 101)
    np.testing.assert_allclose(sigmoid(x) + sigmoid(-x), 1.0, atol=1e-6)


def test_virtual_cb_is_a_real_bond_length():
    """CA-CB in a protein is about 1.53 Angstrom, and the construction is
    independent of where the residue sits."""
    bb = helix(12)
    cb = virtual_cb(bb["n"], bb["ca"], bb["c"])
    d = np.linalg.norm(cb - bb["ca"], axis=-1)
    assert d.shape == (12,)
    # CA-CB in a protein is 1.53 A, and the construction has to reproduce it
    assert 1.45 < d.mean() < 1.60

    # translating the whole residue translates the virtual CB with it
    shift = np.array([100.0, -50.0, 7.0], np.float32)
    shifted = {k: v + shift for k, v in bb.items()}
    cb2 = virtual_cb(shifted["n"], shifted["ca"], shifted["c"])
    np.testing.assert_allclose(cb2 - cb, np.tile(shift, (12, 1)), atol=1e-3)


def test_burial_is_higher_in_the_core_than_at_the_surface():
    bb = sphere(300, radius=12.0)
    burial = sidechain_neighbour_burial(bb["n"], bb["ca"], bb["c"])
    r = np.linalg.norm(bb["ca"], axis=1)
    core = burial[r < 4.0]
    surface = burial[r > 10.5]
    assert core.size > 5 and surface.size > 5
    assert core.mean() > surface.mean()
    # and Rosetta's own cutoffs should separate them
    assert surface.mean() < core.mean()
    assert (burial >= 0).all()


def test_burial_ignores_a_masked_residue_entirely():
    bb = sphere(60, radius=9.0, seed=3)
    mask = np.ones(60, dtype=np.float32)
    mask[5] = 0.0
    masked = sidechain_neighbour_burial(bb["n"], bb["ca"], bb["c"], mask=mask)
    assert masked[5] == 0.0

    # the same as deleting it, for everyone else
    keep = np.ones(60, bool)
    keep[5] = False
    deleted = sidechain_neighbour_burial(
        bb["n"][keep], bb["ca"][keep], bb["c"][keep])
    np.testing.assert_allclose(masked[keep], deleted, atol=1e-5)


def test_exposure_is_one_at_the_surface_and_zero_in_the_core():
    burial = np.array([0.0, 1.0, SURFACE_CUTOFF, 5.0, 20.0], np.float32)
    w = exposure_weight(burial, SURFACE_CUTOFF, temperature=0.25)
    assert w[0] > 0.99
    assert w[2] == pytest.approx(0.5, abs=1e-5)
    assert w[4] < 0.01
    assert (np.diff(w) <= 0).all()


def test_zero_temperature_is_rosettas_hard_test():
    burial = np.array([0.0, 1.999, 2.001, 5.0], np.float32)
    w = exposure_weight(burial, SURFACE_CUTOFF, temperature=0.0)
    np.testing.assert_array_equal(w, np.array([1.0, 1.0, 0.0, 0.0], np.float32))


def test_interface_weight_is_zero_for_a_distant_target():
    a = helix(10)
    far = helix(10, start=(0.0, 0.0, 500.0))
    cb_a = virtual_cb(a["n"], a["ca"], a["c"])
    cb_b = virtual_cb(far["n"], far["ca"], far["c"])
    w = interface_weight(cb_a, cb_b)
    assert w.shape == (10,)
    assert (w < 1e-6).all()


def test_interface_weight_is_one_for_a_touching_target():
    a = helix(10)
    near = helix(10, start=(5.0, 0.0, 0.0))
    cb_a = virtual_cb(a["n"], a["ca"], a["c"])
    cb_b = virtual_cb(near["n"], near["ca"], near["c"])
    w = interface_weight(cb_a, cb_b)
    assert w.max() > 0.9


def test_interface_weight_is_monotone_in_separation():
    a = helix(10)
    cb_a = virtual_cb(a["n"], a["ca"], a["c"])
    means = []
    for offset in (5.0, 8.0, 12.0, 20.0, 40.0):
        b = helix(10, start=(offset, 0.0, 0.0))
        cb_b = virtual_cb(b["n"], b["ca"], b["c"])
        means.append(float(interface_weight(cb_a, cb_b).mean()))
    assert means == sorted(means, reverse=True)


def test_position_weights_on_a_monomer_has_no_interface():
    bb = helix(20)
    w = position_weights(bb["n"], bb["ca"], bb["c"])
    assert set(w) == {"burial", "exposure", "interface"}
    assert (w["interface"] == 0).all()
    assert w["exposure"].shape == (20,)


def test_position_weights_masks_an_incomplete_residue_to_zero():
    bb = helix(20)
    mask = np.ones(20, dtype=np.float32)
    mask[3] = 0.0
    w = position_weights(bb["n"], bb["ca"], bb["c"], mask=mask)
    assert w["exposure"][3] == 0.0
    assert w["interface"][3] == 0.0


def test_target_is_not_included_in_the_burial_count():
    """Rosetta splits the pose by chain first. If the target were included,
    adding it would bury the interface residues."""
    a = helix(16)
    b = helix(16, start=(6.0, 0.0, 0.0))
    alone = position_weights(a["n"], a["ca"], a["c"])
    with_target = position_weights(a["n"], a["ca"], a["c"],
                                   b["n"], b["ca"], b["c"])
    np.testing.assert_allclose(alone["burial"], with_target["burial"], atol=0)
    np.testing.assert_allclose(alone["exposure"], with_target["exposure"], atol=0)
    assert with_target["interface"].max() > 0.5


# --- against the JAX original ------------------------------------------------

def _jax_reference():
    """The original JAX implementation, transcribed for comparison only."""
    import jax as _jax
    import jax.numpy as jnp

    DIST_MIDPOINT, DIST_EXPONENT = 9.0, 1.0
    ANGLE_SHIFT, ANGLE_EXPONENT = 0.5, 2.0

    def ref_virtual_cb(n, ca, c):
        b = ca - n
        cc = c - ca
        a = jnp.cross(b, cc)
        return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca

    def ref_burial(n, ca, c, mask=None):
        cb = ref_virtual_cb(n, ca, c)
        L = ca.shape[0]
        u = cb - ca
        u = u / (jnp.linalg.norm(u, axis=-1, keepdims=True) + 1e-8)
        v = cb[None, :, :] - ca[:, None, :]
        d = jnp.linalg.norm(v, axis=-1)
        v_hat = v / (d[..., None] + 1e-8)
        dist_factor = _jax.nn.sigmoid(-DIST_EXPONENT * (d - DIST_MIDPOINT))
        cos_t = jnp.einsum("id,ijd->ij", u, v_hat)
        angle_factor = jnp.where(
            cos_t > -ANGLE_SHIFT,
            ((cos_t + ANGLE_SHIFT) / (1.0 + ANGLE_SHIFT)) ** ANGLE_EXPONENT,
            0.0)
        w = dist_factor * angle_factor
        w = w * (1.0 - jnp.eye(L))
        if mask is not None:
            w = w * mask[None, :] * mask[:, None]
        return w.sum(-1)

    def ref_interface(cb_b, cb_t, cutoff=8.0, temp=1.0):
        d = jnp.linalg.norm(cb_b[:, None, :] - cb_t[None, :, :], axis=-1)
        p = _jax.nn.sigmoid((cutoff - d) / temp)
        return 1.0 - jnp.prod(1.0 - p, axis=1)

    def ref_exposure(burial, surface_cutoff=2.0, temperature=0.5):
        return _jax.nn.sigmoid((surface_cutoff - burial) / temperature)

    return ref_virtual_cb, ref_burial, ref_interface, ref_exposure


@pytest.fixture(scope="module")
def reference():
    pytest.importorskip("jax", reason="JAX is only needed to check the port")
    return _jax_reference()


def test_virtual_cb_matches_jax(reference):
    ref_virtual_cb = reference[0]
    bb = sphere(40, seed=7)
    np.testing.assert_allclose(
        virtual_cb(bb["n"], bb["ca"], bb["c"]),
        np.asarray(ref_virtual_cb(bb["n"], bb["ca"], bb["c"])),
        atol=2e-5)


def test_burial_matches_jax(reference):
    ref_burial = reference[1]
    for seed in (0, 1, 2):
        bb = sphere(80, radius=11.0, seed=seed)
        np.testing.assert_allclose(
            sidechain_neighbour_burial(bb["n"], bb["ca"], bb["c"]),
            np.asarray(ref_burial(bb["n"], bb["ca"], bb["c"])),
            atol=2e-4)


def test_masked_burial_matches_jax(reference):
    ref_burial = reference[1]
    bb = sphere(50, radius=10.0, seed=4)
    mask = np.ones(50, dtype=np.float32)
    mask[[2, 9, 30]] = 0.0
    np.testing.assert_allclose(
        sidechain_neighbour_burial(bb["n"], bb["ca"], bb["c"], mask=mask),
        np.asarray(ref_burial(bb["n"], bb["ca"], bb["c"], mask=mask)),
        atol=2e-4)


def test_interface_matches_jax(reference):
    ref_interface = reference[2]
    a = helix(24)
    b = helix(24, start=(7.0, 1.0, 0.0))
    cb_a = virtual_cb(a["n"], a["ca"], a["c"])
    cb_b = virtual_cb(b["n"], b["ca"], b["c"])
    np.testing.assert_allclose(
        interface_weight(cb_a, cb_b),
        np.asarray(ref_interface(cb_a, cb_b)),
        atol=2e-5)


def test_exposure_matches_jax(reference):
    ref_exposure = reference[3]
    burial = np.linspace(0.0, 12.0, 97).astype(np.float32)
    for temperature in (0.25, 0.5, 1.0):
        np.testing.assert_allclose(
            exposure_weight(burial, 2.0, temperature),
            np.asarray(ref_exposure(burial, 2.0, temperature)),
            atol=2e-6)


def test_position_weights_matches_jax_end_to_end(reference):
    ref_virtual_cb, ref_burial, ref_interface, ref_exposure = reference
    a = sphere(60, radius=10.0, seed=11)
    b = sphere(40, radius=8.0, seed=12)
    b = {k: v + np.array([16.0, 0.0, 0.0], np.float32) for k, v in b.items()}

    got = position_weights(a["n"], a["ca"], a["c"], b["n"], b["ca"], b["c"],
                           temperature=0.25)
    want_burial = ref_burial(a["n"], a["ca"], a["c"])
    want = {
        "burial": np.asarray(want_burial),
        "exposure": np.asarray(ref_exposure(want_burial, 2.0, 0.25)),
        "interface": np.asarray(ref_interface(
            ref_virtual_cb(a["n"], a["ca"], a["c"]),
            ref_virtual_cb(b["n"], b["ca"], b["c"]))),
    }
    for key, expected in want.items():
        np.testing.assert_allclose(got[key], expected, atol=3e-4,
                                   err_msg=f"{key} differs from the JAX original")
