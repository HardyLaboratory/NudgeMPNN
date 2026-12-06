"""The package surface, and the two claims the README makes about it."""

import importlib
import pkgutil
import subprocess
import sys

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


def test_the_converter_runs_where_only_torch_lives():
    """``esm-convert`` declares torch and fair-esm, and deliberately not jax.

    So the converter has to reach the architecture table and the alphabet
    without importing the JAX port. It reached them through
    ``nudgempnn.esm.model``, which imports jax at module scope, and conversion
    died on a bare ImportError after loading the checkpoint.
    """
    from nudgempnn.esm.vocab import ESM2_CONFIGS, ESM2_TOKS

    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'jax' or name.startswith('jax.'):\n"
        "            raise ImportError('no jax in an esm-convert environment')\n"
        "sys.meta_path.insert(0, Block())\n"
        "from nudgempnn.esm.convert import ESM2_CONFIGS, ESM2_TOKS\n"
        "import nudgempnn.esm.weights\n"
        "print(len(ESM2_CONFIGS), len(ESM2_TOKS))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == [str(len(ESM2_CONFIGS)), str(len(ESM2_TOKS))]


def test_the_sampler_helpers_import_without_haiku():
    """``design_sequence`` reads a prepped model's ``S`` with numpy and nothing
    else, so a caller holding only the esm extra must be able to reach it. The
    patched decode loop is the part that needs haiku, and it is imported on
    demand instead."""
    code = (
        "import sys;"
        "from nudgempnn.sampler import design_sequence;"
        "print(','.join(m for m in ('haiku', 'colabdesign') if m in sys.modules))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stderr
    assert not done.stdout.strip(), f"importing it pulled in {done.stdout.strip()}"
