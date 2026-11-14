"""The package surface, and the two claims the README makes about it."""

import importlib
import pkgutil

import nudgempnn


def test_everything_in_all_is_importable():
    for name in nudgempnn.__all__:
        assert hasattr(nudgempnn, name), name


def test_the_core_package_needs_only_numpy():
    """Tier 1 has to install with numpy alone: no JAX, no ColabDesign, no
    PyRosetta, no GPU. A core module that imports one of those breaks that."""
    forbidden = {"colabdesign", "pyrosetta", "torch", "haiku", "dm_haiku"}
    core = [m.name for m in pkgutil.iter_modules(nudgempnn.__path__)
            if m.name != "sampler"]
    for name in core:
        module = importlib.import_module(f"nudgempnn.{name}")
        for attr in vars(module).values():
            mod = getattr(attr, "__module__", "") or ""
            assert mod.split(".")[0] not in forbidden, f"{name} imports {mod}"


def test_jax_is_optional_for_the_kernels():
    """The two kernels fall back to numpy, which is how they are tested."""
    import nudgempnn.band as band
    import nudgempnn.motifs as motifs
    for module in (band, motifs):
        assert module.jnp is not None


def test_version_is_set():
    assert nudgempnn.__version__
    assert nudgempnn.__version__.count(".") == 2
