#!/usr/bin/env python3
"""Convert a fair-esm ESM-2 checkpoint into the layout :mod:`nudgempnn.esm.model`
reads.

Run this **once**, wherever ``torch`` and ``fair-esm`` live. Bias time never
imports either, and never imports this module: it reads only the ``.npz`` +
``.json`` pair written here. Nothing here imports jax, so a conversion
environment needs no JAX either.

    pip install 'nudgeMPNN[esm-convert]'
    python -m nudgempnn.esm.convert --model esm2_t33_650M_UR50D --out-dir DIR

Output, per model:

    <out-dir>/<model>.npz    flat ``name -> array`` archive
    <out-dir>/<model>.json   architecture + alphabet + provenance sidecar

Layout notes
------------
* Linear kernels are transposed on the way out (torch ``[out, in]`` ->
  ``[in, out]``) so the JAX hot path is a plain ``x @ kernel``.
* Per-layer tensors are **stacked** along a new leading axis of size
  ``num_layers``, because the JAX forward pass runs the blocks under
  ``lax.scan``. Stacking here means the loader does no reshaping at all.
* ``contact_head`` is dropped: the naturalness term does not use contacts.
* ``rot_emb.inv_freq`` is **kept**, as ``rotary_inv_freq``. It is a registered
  buffer, so the released checkpoints carry float16-rounded values and fair-esm
  runs with those. Recomputing the frequencies from ``head_dim`` is more
  accurate and reproduces a different model, so the stored values are what
  travels. See :func:`nudgempnn.esm.model.rotary_tables`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

# vocab.py, not model.py: the architecture table and the alphabet are plain
# data, and reaching them through the JAX port would make jax a dependency of a
# conversion that runs where only torch lives.
from .vocab import ESM2_CONFIGS, ESM2_TOKS

# Keys we intentionally do not carry over.
_SKIP_PREFIXES = ("contact_head.",)
_SKIP_SUFFIXES = ("rot_emb.inv_freq",)


def _t(x):
    """torch tensor -> float32 numpy."""
    return np.asarray(x.detach().cpu().float().numpy())


def convert(model_name: str, out_dir: str, torch_hub_dir: str | None = None) -> str:
    try:
        import esm
        import torch  # noqa: F401  # imported for its side effect on esm's loader
    except ImportError as exc:  # pragma: no cover - operator-facing message
        raise SystemExit(
            "nudgempnn.esm.convert needs torch + fair-esm:\n"
            "    pip install 'nudgeMPNN[esm-convert]'\n"
            f"(import failed: {exc})"
        ) from exc

    if torch_hub_dir:
        os.environ["TORCH_HOME"] = torch_hub_dir

    if model_name not in ESM2_CONFIGS:
        raise SystemExit(
            f"unknown model '{model_name}'; known: {sorted(ESM2_CONFIGS)}"
        )

    print(f"[convert] loading {model_name} via fair-esm (downloads on first use)...")
    model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
    model.eval()

    # Fail loudly if upstream ever reorders the vocabulary: every amino-acid
    # column index in the loss depends on this list.
    if list(alphabet.all_toks) != list(ESM2_TOKS):
        raise SystemExit(
            "fair-esm alphabet does not match nudgempnn.esm.vocab.ESM2_TOKS.\n"
            f"  fair-esm: {list(alphabet.all_toks)}\n"
            f"  expected: {list(ESM2_TOKS)}\n"
            "Update ESM2_TOKS (and re-check the column mapping) before proceeding."
        )

    cfg = ESM2_CONFIGS[model_name]
    num_layers = cfg["num_layers"]
    sd = model.state_dict()

    out = {}
    out["embed_tokens"] = _t(sd["embed_tokens.weight"])            # [V, D]

    # ---- per-layer, stacked along a new leading axis -----------------------
    def stack(fmt, transpose=False):
        mats = []
        for i in range(num_layers):
            arr = _t(sd[fmt.format(i=i)])
            mats.append(arr.T if transpose else arr)
        return np.stack(mats, axis=0)

    layer_spec = {
        "self_attn_layer_norm.scale": ("layers.{i}.self_attn_layer_norm.weight", False),
        "self_attn_layer_norm.bias": ("layers.{i}.self_attn_layer_norm.bias", False),
        "q_proj.kernel": ("layers.{i}.self_attn.q_proj.weight", True),
        "q_proj.bias": ("layers.{i}.self_attn.q_proj.bias", False),
        "k_proj.kernel": ("layers.{i}.self_attn.k_proj.weight", True),
        "k_proj.bias": ("layers.{i}.self_attn.k_proj.bias", False),
        "v_proj.kernel": ("layers.{i}.self_attn.v_proj.weight", True),
        "v_proj.bias": ("layers.{i}.self_attn.v_proj.bias", False),
        "out_proj.kernel": ("layers.{i}.self_attn.out_proj.weight", True),
        "out_proj.bias": ("layers.{i}.self_attn.out_proj.bias", False),
        "final_layer_norm.scale": ("layers.{i}.final_layer_norm.weight", False),
        "final_layer_norm.bias": ("layers.{i}.final_layer_norm.bias", False),
        "fc1.kernel": ("layers.{i}.fc1.weight", True),
        "fc1.bias": ("layers.{i}.fc1.bias", False),
        "fc2.kernel": ("layers.{i}.fc2.weight", True),
        "fc2.bias": ("layers.{i}.fc2.bias", False),
    }
    for out_key, (fmt, transpose) in layer_spec.items():
        out[f"layers.{out_key}"] = stack(fmt, transpose)

    # ---- rotary inverse frequencies ---------------------------------------
    # These are a *registered buffer*, so they travel in the checkpoint and are
    # loaded over the analytically-computed value. In the released ESM-2
    # checkpoints the stored values are float16-rounded (e.g. 0.31616211 where
    # 1/10000**(2/16) = 0.31622776), and fair-esm runs with the rounded ones.
    # Recomputing them analytically therefore does NOT reproduce the reference
    # model: the discrepancy grows with sequence position and shifts every
    # logit. Export what the checkpoint actually contains.
    inv_freq_keys = [k for k in sd if k.endswith("rot_emb.inv_freq")]
    if inv_freq_keys:
        inv_freqs = [_t(sd[k]) for k in sorted(inv_freq_keys)]
        for other in inv_freqs[1:]:
            if not np.array_equal(other, inv_freqs[0]):
                raise SystemExit(
                    "per-layer rot_emb.inv_freq buffers differ; "
                    "nudgempnn.esm.model assumes one shared rotary table "
                    "across layers."
                )
        out["rotary_inv_freq"] = inv_freqs[0]
        print(f"[convert] exported rotary inv_freq from checkpoint "
              f"({len(inv_freq_keys)} identical per-layer buffers)")

    # ---- trunk tail + LM head ---------------------------------------------
    out["emb_layer_norm_after.scale"] = _t(sd["emb_layer_norm_after.weight"])
    out["emb_layer_norm_after.bias"] = _t(sd["emb_layer_norm_after.bias"])
    out["lm_head.dense.kernel"] = _t(sd["lm_head.dense.weight"]).T
    out["lm_head.dense.bias"] = _t(sd["lm_head.dense.bias"])
    out["lm_head.layer_norm.scale"] = _t(sd["lm_head.layer_norm.weight"])
    out["lm_head.layer_norm.bias"] = _t(sd["lm_head.layer_norm.bias"])
    out["lm_head.bias"] = _t(sd["lm_head.bias"])

    # RobertaLMHead ties its output projection to the input embedding, so the
    # checkpoint carries `lm_head.weight` as a duplicate of `embed_tokens.weight`.
    # The JAX side reuses `embed_tokens` directly; assert the tying rather than
    # quietly dropping a tensor that might not be a duplicate.
    if ("lm_head.weight" in sd
            and not np.array_equal(_t(sd["lm_head.weight"]), out["embed_tokens"])):
        raise SystemExit(
            "lm_head.weight is not tied to embed_tokens.weight in this "
            "checkpoint; nudgempnn.esm.model.lm_head assumes tying and would "
            "be wrong."
        )

    # Sanity: every checkpoint tensor is either consumed or explicitly skipped.
    consumed = {"embed_tokens.weight", "lm_head.weight", "emb_layer_norm_after.weight",
                "emb_layer_norm_after.bias", "lm_head.dense.weight",
                "lm_head.dense.bias", "lm_head.layer_norm.weight",
                "lm_head.layer_norm.bias", "lm_head.bias"}
    for fmt, _ in layer_spec.values():
        consumed.update(fmt.format(i=i) for i in range(num_layers))
    unconsumed = [
        k for k in sd
        if k not in consumed
        and not k.startswith(_SKIP_PREFIXES)
        and not k.endswith(_SKIP_SUFFIXES)
    ]
    if unconsumed:
        raise SystemExit(
            "checkpoint contains tensors this converter does not handle:\n  "
            + "\n  ".join(sorted(unconsumed))
        )

    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, f"{model_name}.npz")
    json_path = os.path.join(out_dir, f"{model_name}.json")

    np.savez(npz_path, **out)

    digest = hashlib.sha256()
    with open(npz_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)

    meta = {
        "model": model_name,
        "num_layers": num_layers,
        "embed_dim": cfg["embed_dim"],
        "attention_heads": cfg["attention_heads"],
        "vocab_size": int(out["embed_tokens"].shape[0]),
        "alphabet": list(alphabet.all_toks),
        "prepend_bos": bool(alphabet.prepend_bos),
        "append_eos": bool(alphabet.append_eos),
        "layer_norm_eps": 1e-5,
        "token_dropout": True,
        "converter": "python -m nudgempnn.esm.convert",
        "source": "fair-esm (facebookresearch/esm), MIT",
        "npz_sha256": digest.hexdigest(),
    }
    with open(json_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    total = sum(int(np.prod(v.shape)) for v in out.values())
    print(f"[convert] wrote {npz_path}")
    print(f"[convert] wrote {json_path}")
    print(f"[convert] {total / 1e6:.1f}M parameters, {os.path.getsize(npz_path) / 1e9:.2f} GB f32")
    return npz_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="esm2_t33_650M_UR50D",
                    help="fair-esm checkpoint name (default: %(default)s)")
    ap.add_argument("--out-dir", required=True,
                    help="directory to write <model>.npz and <model>.json into")
    ap.add_argument("--torch-hub-dir", default=None,
                    help="override TORCH_HOME for the checkpoint download cache")
    args = ap.parse_args(argv)

    # Allow running from a checkout without installing the package: what has to
    # be importable is `nudgempnn`, so the directory to add is the one holding
    # it. Appended rather than inserted, and never the package's own directory,
    # because that holds a subpackage called `esm`: in front of sys.path it
    # shadows fair-esm's top-level `esm`, and the relative imports in this
    # package's esm/ then escape it, which is the one import this command
    # cannot do without.
    package_parent = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if package_parent not in sys.path:
        sys.path.append(package_parent)

    convert(args.model, args.out_dir, args.torch_hub_dir)


if __name__ == "__main__":
    main()
