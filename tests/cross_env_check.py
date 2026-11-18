#!/usr/bin/env python
"""Cross-environment check of the ESM-2 port: torch here, jax there.

Holds the forward pass to the published PyTorch model, which the pytest suite
does not. The environment that converts the weights (torch + fair-esm) is never
the one that runs designs, and a design container typically ships jax but no
pytest and no torch, so this uses the standard library, numpy and jax only.

Two modes:

``--emit-golden PATH``
    Run in the conversion environment (torch + fair-esm). Computes reference
    logits and PLL values with the PyTorch model, verifies the JAX port against
    them, and writes both to ``PATH``.

``--check-golden PATH``
    Run inside the container. Recomputes with the container's own jax and
    asserts it reproduces the stored PyTorch reference. This is what proves the
    port behaves identically on the jax version that actually runs designs --
    without needing torch anywhere near the container.

Example::

    # conversion environment, where torch and fair-esm live
    python tests/cross_env_check.py --emit-golden /scratch/esm_golden.npz

    # wherever designs actually run
    apptainer exec -B /scratch:/scratch design.sif \\
        python tests/cross_env_check.py --check-golden /scratch/esm_golden.npz
"""

import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SEQUENCES = {
    "short": "MKTAYIAKQRQISFVKSHFSRQ",
    "designed_binder": "SLEELRERLLKLAEEAKRLAEELKRRGDPEAIRLLEEAVRLLEEAARLLGG",
}

FAILURES = []


def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}{(' -- ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)
    return ok


def one_hot_aa(seq, restypes):
    idx = {a: i for i, a in enumerate(restypes)}
    out = np.zeros((len(seq), len(restypes)), dtype=np.float32)
    for i, aa in enumerate(seq):
        out[i, idx[aa]] = 1.0
    return out


def mean_logprob(params, aa, num_heads, mode="unmasked"):
    """The sequence's mean log-probability under its own distribution.

    The engine's ``soft_pll`` did not move here; this is the same contraction of
    the same profile, which is the identity that loss was pinned to.
    """
    from nudgempnn.esm import position_logprobs

    logp = position_logprobs(params, aa, num_heads, mode=mode)
    return float((aa * logp).sum(-1).mean())


def compute_jax(model_name, weights_dir):
    """-> (logits per sequence, mean log-prob per sequence, handles)."""
    import jax.numpy as jnp

    from nudgempnn.alphabet import RESTYPES
    from nudgempnn.esm.model import (CLS_IDX, EOS_IDX, ESM2_TOK_TO_IDX,
                                     esm2_forward, tokens_to_onehot)
    from nudgempnn.esm.vocab import ESM2_CONFIGS
    from nudgempnn.esm.weights import load_esm2_params

    params = load_esm2_params(model_name, weights_dir=weights_dir, dtype="float32")
    nh = ESM2_CONFIGS[model_name]["attention_heads"]

    logits, plls = {}, {}
    for name, seq in SEQUENCES.items():
        toks = [CLS_IDX] + [ESM2_TOK_TO_IDX[a] for a in seq] + [EOS_IDX]
        soft = tokens_to_onehot(jnp.asarray([toks]))
        logits[name] = np.asarray(esm2_forward(params, soft, nh))[0]

        aa = jnp.asarray(one_hot_aa(seq, RESTYPES))
        plls[name] = mean_logprob(params, aa, nh)
    return logits, plls, (params, nh)


def emit_golden(path, model_name, weights_dir):
    import esm
    import torch

    print(f"Computing PyTorch reference for {model_name}...")
    model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
    model.eval()
    bc = alphabet.get_batch_converter()

    ref_logits, ref_plls = {}, {}
    for name, seq in SEQUENCES.items():
        _, _, tokens = bc([("x", seq)])
        with torch.no_grad():
            out = model(tokens)["logits"]
            ref_logits[name] = out.numpy()[0]
            logp = torch.log_softmax(out.double(), dim=-1).numpy()[0]
        ref_plls[name] = float(np.mean(
            [logp[i + 1, alphabet.get_idx(a)] for i, a in enumerate(seq)]
        ))

    print("Verifying the JAX port against it...")
    jax_logits, jax_plls, _ = compute_jax(model_name, weights_dir)
    for name in SEQUENCES:
        d = np.abs(ref_logits[name] - jax_logits[name]).max()
        check(f"logits parity [{name}]", d < 2e-4, f"max|diff| = {d:.3e}")
        dp = abs(ref_plls[name] - jax_plls[name])
        check(f"mean log-prob parity [{name}]", dp < 2e-4, f"|diff| = {dp:.3e}")

    payload = {"model": np.array(model_name)}
    for name in SEQUENCES:
        payload[f"logits__{name}"] = ref_logits[name]
        payload[f"pll__{name}"] = np.array(ref_plls[name])
    np.savez(path, **payload)
    print(f"Wrote golden reference -> {path}")


def check_golden(path, model_name, weights_dir):
    golden = np.load(path, allow_pickle=False)
    stored_model = str(golden["model"])
    if stored_model != model_name:
        print(f"NOTE: golden file was built for {stored_model}; using that.")
        model_name = stored_model

    import jax

    print(f"jax {jax.__version__} on {jax.default_backend()}")
    jax_logits, jax_plls, (params, nh) = compute_jax(model_name, weights_dir)

    print("\nNumerical agreement with the stored PyTorch reference:")
    for name in SEQUENCES:
        d = np.abs(golden[f"logits__{name}"] - jax_logits[name]).max()
        check(f"logits [{name}]", d < 2e-4, f"max|diff| = {d:.3e}")
        am = (golden[f"logits__{name}"].argmax(-1) == jax_logits[name].argmax(-1)).all()
        check(f"argmax [{name}]", bool(am))
        dp = abs(float(golden[f"pll__{name}"]) - jax_plls[name])
        check(f"mean log-prob [{name}]", dp < 2e-4, f"|diff| = {dp:.3e}")

    print("\nEnvironment-specific checks:")
    import jax.numpy as jnp

    from nudgempnn.alphabet import RESTYPES
    from nudgempnn.esm import aa20_to_esm_matrix, position_logprobs

    # Optional here, and only Tier 2 needs it; where present the two alphabets
    # must agree or the profile biases the wrong residues.
    try:
        from colabdesign.af.alphafold.common import residue_constants as rc
        check("colabdesign restypes match nudgempnn.alphabet.RESTYPES",
              list(rc.restypes) == list(RESTYPES))
    except ImportError:
        print("  [skip] colabdesign not installed; Tier 1 and the esm term do "
              "not need it")

    mat = aa20_to_esm_matrix()
    check("aa map is 20 distinct ESM columns",
          mat.shape[0] == 20 and len(set(mat.argmax(1).tolist())) == 20)

    seq = SEQUENCES["designed_binder"]
    aa = jnp.asarray(one_hot_aa(seq, RESTYPES))
    for mode in ("unmasked", "masked_full"):
        value = mean_logprob(params, aa, nh, mode=mode)
        check(f"mean log-prob, mode '{mode}', finite and negative",
              np.isfinite(value) and value < 0, f"{value:.4f}")

    short = jnp.asarray(one_hot_aa(SEQUENCES["short"], RESTYPES))
    profile = np.asarray(position_logprobs(params, short, nh, mode="masked_full"))
    check("masked-marginal profile is [L, 20] and finite",
          profile.shape == (len(SEQUENCES["short"]), 20)
          and bool(np.isfinite(profile).all()),
          f"shape {profile.shape}")

    def loss(x):
        logp = position_logprobs(params, jax.nn.softmax(x), nh, mode="unmasked",
                                 remat=True)
        return -(jax.nn.softmax(x) * logp).sum(-1).mean()

    g = np.asarray(jax.jit(jax.grad(loss))(jnp.asarray(np.zeros((12, 20), np.float32))))
    check("gradient under jit is finite and non-zero",
          bool(np.isfinite(g).all() and np.abs(g).max() > 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--emit-golden", metavar="PATH")
    g.add_argument("--check-golden", metavar="PATH")
    ap.add_argument("--model", default=os.environ.get("NUDGEMPNN_ESM2_TEST_MODEL",
                                                      "esm2_t6_8M_UR50D"))
    ap.add_argument("--weights-dir", default=os.environ.get("NUDGEMPNN_ESM2_DIR"))
    args = ap.parse_args()

    print(f"nudgeMPNN ESM-2 cross-environment check ({args.model})")
    print(f"repo: {REPO_ROOT}")
    if args.emit_golden:
        emit_golden(args.emit_golden, args.model, args.weights_dir)
    else:
        check_golden(args.check_golden, args.model, args.weights_dir)

    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
