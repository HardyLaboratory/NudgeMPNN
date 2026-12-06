# NudgeMPNN

NudgeMPNN is a developability bias for binder design using [ProteinMPNN](https://github.com/dauparas/ProteinMPNN).

NudgeMPNN provides five developability terms to bias ProteinMPNN's output logits: surface
hydrophobicity away from the interface (`hyd`), oxidation-prone exposed methionine
and tryptophan (`ox`), sequence naturalness according to ESM-2 (`esm`), a net-charge band (`chg`), and sequence-liability motifs (`mot`).
The first three export as a bias
matrix that ProteinMPNN can read through --bias_by_res_jsonl; the other
two are measured on the sequence while it is being decoded and run inside a
patched decode loop using ColabDesign.

| term | bias against | weight | requirements |
|---|---|---|---|
| `hyd` | solvent-exposed hydrophobic residues away from the interface | 3.0 logit units | static matrix |
| `ox` | solvent-exposed oxidation sensitive residues (methionine and tryptophan) | 3.0 logit units | static matrix |
| `esm` | what ESM-2 prefers at each position | 0.3 logit units | needs the esm extra |
| `chg` | net charge outside -2 to +2 e | 1.0 logit units | needs the sampler |
| `mot` | `NG`/`NS`/`NT`, `DG`/`DP`, and `N`-X-`S`/`T` sequons | 2.0 logit units | needs the sampler |


## Installation

NudgeMPNN requires Python 3.10 or newer.

### Minimal installation ("ox" + "hyd")
```bash
pip install .                 # numpy only
```

### ESM installation ("esm")

Convert ESM weights (requires PyTorch and generates ~2.6 GB of float32 weights)

```bash
pip install '.[esm-convert]' # torch + fair-esm
python -m nudgempnn.esm.convert --model esm2_t33_650M_UR50D \
    --out-dir ~/.cache/nudgempnn/esm2
```

Install ESM requirements

```bash
pip install '.[esm]' # jax
```

### Sampler installation ("chg" + "mot")
The patched sampler also needs JAX and ColabDesign:

```bash
pip install '.[sampler]'      # adds the patched sampler: jax, dm-haiku
pip install git+https://github.com/sokrypton/ColabDesign.git
```


## ProteinMPNN (ox + hyd + esm terms only)

Fetch the source code of [ProteinMPNN](https://github.com/dauparas/ProteinMPNN)

```bash
git clone https://github.com/dauparas/ProteinMPNN.git
```

Then install PyTorch into the same environment, **either** the CPU build:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**or** a CUDA build. Pick the CUDA version your driver supports (check
`nvidia-smi`) and use the matching index,
for example CUDA 12.1:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Prepare the bias JSONL file from the binder PDB file. Only `hyd`, `ox`, and `esm` terms can be used. For example, if the binder chain is 'A' and you want to apply all three terms:

```bash
nudgempnn bias \
    --pdb examples/binder.pdb --design-chain A --terms hyd,ox,esm \
    --format proteinmpnn --out bias_by_res.jsonl
```

`--design-chain` is the chain whose sequence is being designed. Every other
chain in the file is treated as the target, and those chains are used to locate
the interface. Override them with `--target-chain`, or pass `--monomer` for
none.

The output bias file contains a nested array with floats for each residue.

```
{"<pdb name>": {"<chain letter>": [[21 floats], ... one row per residue]}}
```

Next, provide the bias JSONL file to ProteinMPPN, specifying the chain to be designed e.g. A.

```bash
python ProteinMPNN/protein_mpnn_run.py \
    --pdb_path examples/binder.pdb --pdb_path_chains A \
    --bias_by_res_jsonl bias_by_res.jsonl \
    --out_folder out --num_seq_per_target 8
```


## ColabDesign (compatible with all terms)

Install [ColabDesign](https://github.com/sokrypton/ColabDesign)

```bash
pip install git+https://github.com/sokrypton/ColabDesign.git
```

For a PDB file containing a binder chain (A) and a target chain (B):

```bash
nudgempnn sample --pdb examples/binder.pdb --design-chain A \
    --terms hyd,ox,chg,mot,esm --num 8 --control --out designs.fasta
```

`--control` samples the same backbone with every term off, which produces an
unbiased sequence for comparison.

Alternatively, you can use python:

```python
from colabdesign.mpnn import mk_mpnn_model
from nudgempnn import axes_for_terms
from nudgempnn.sampler import apply_composition_bias

mpnn_model = mk_mpnn_model()
mpnn_model.prep_inputs(pdb_filename="examples/binder.pdb", chain="A,B", fix_pos="B")

axes = axes_for_terms(["hyd", "ox", "chg", "mot", "esm"])
delta = apply_composition_bias(mpnn_model, axes, "A")

seqs = mpnn_model.sample(num=8, temperature=0.1)
print(seqs["seq"])
```


## Scoring sequences

```bash
nudgempnn score --seq MKWLLEAVRKSGMWDNGTKEEL
```

That reports net charge in e, the isoelectric point, the exposed-prone
methionine and tryptophan count, and the three motif counts. Run it on both
decodes, biased and unbiased, then compare the distributions.

`nudgempnn bias --report report.tsv` writes a row per residue. Each row gives
the burial count, soft exposure and soft interface membership, along with the
largest penalty in that row and the residue that penalty discourages.

## Known gaps

- PDB only. mmCIF is not read, and AlphaFold3 and Boltz both write it, so
  convert first: `gemmi convert in.cif out.pdb`.
- The isoelectric-point term (`repel_band` mode) is in the library, but it is
  not one of the four validated terms.
- `profile` mode takes a per-position preference matrix. No profile ships with
  the package, so supply your own, from a PSSM or a language model.

## Licence

MIT. The vendored ColabDesign sampler keeps its own notice, which is in
`LICENSE`. ProteinMPNN is not redistributed here.
