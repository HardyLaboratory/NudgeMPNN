# NudgeMPNN

NudgeMPNN is a developability bias for binder design using [ProteinMPNN](https://github.com/dauparas/ProteinMPNN). A developability bias for ProteinMPNN. **ProteinMPNN itself is unmodified and has not been retrained.**

Binder design pipelines hallucinate a backbone, and ProteinMPNN then writes the
sequence onto it. ProteinMPNN changes a median 63.4% of the residues, so any
property that depends on which residue sits at which position is lost at that
step.

Backbone design determines the shape. ProteinMPNN rewrites the sequence, so
NudgeMPNN changes only the sequence and leaves the backbone unaltered. NudgeMPNN
adds terms to ProteinMPNN's output logits, computed from the backbone
coordinates. There are three inputs: the burial count, a soft surface-exposure
membership, and a soft cross-chain contact probability. The three terms vary
with the structure.

The package reads a PDB and writes a bias file, and provides a command line for
those operations. Nothing is retrained. There are no weights to distribute.

NudgeMPNN provides five developability terms to bias ProteinMPNN's output logits: surface
hydrophobicity away from the interface (`hyd`), oxidation-prone exposed methionine
and tryptophan (`ox`), sequence naturalness according to ESM-2 (`esm`), a net-charge band (`chg`), and sequence-liability motifs (`mot`).
The first three export as a bias
matrix that ProteinMPNN can read through --bias_by_res_jsonl; the other
two are measured on the sequence while it is being decoded and run inside a
patched decode loop using ColabDesign.

Five terms and the weight default.

| term | what it biases | weight | requirements |
|---|---|---|---|
| `hyd` | against solvent-exposed hydrophobic residues away from the interface | 3.0 logit units | static matrix |
| `ox` | against solvent-exposed oxidation sensitive residues (methionine and tryptophan) | 3.0 logit units | static matrix |
| `esm` | what ESM-2 prefers at each position | 0.3 logit units | needs the esm extra |
| `chg` | against net charge outside -2 to +2 e | 1.0 logit units | needs the sampler |
| `mot` | against `NG`/`NS`/`NT`, `DG`/`DP`, and `N`-X-`S`/`T` sequons | 2.0 logit units | needs the sampler |
| `esm` | toward what ESM-2 expects at each position | 0.3 logit units | needs the esm extra |

The first four ran on 624 backbones, one term at a time, against one shared
control decode. `esm` ran separately. Run `esm` alone: stacked with `ox` it
lifts exposed methionine and tryptophan by 0.191, against the 0.127 margin `ox`
holds. See [the ESM-2 term](#esm-2-term) below.

The command line applies these weights unless you pass `--weight TERM=VALUE`,
and `axes_for_terms` does the same. `nudgempnn terms` prints the table.

`hyd` is masked to the exposed non-interface surface. That masking is what
separates this term from a global hydrophobicity penalty. Hydrophobicity is
desirable where binding buries it and undesirable elsewhere: the hydrophobic
effect drives interface affinity, while exposed hydrophobic patches away from
the binding site drive aggregation. BindCraft's own `Surface_Hydrophobicity`
filter does not make this distinction. It is computed on the binder chain split
out alone, so the interface face counts as "surface", and minimising it
therefore strips the interface too. At weight 1.0, interface hydrophobicity fell
12.4 points. The confidence interval excluded zero.

## The two parts

NudgeMPNN has two parts, and either one can be used on its own. `hyd` and `ox`
are the lightweight pair: both are single-residue properties, so both can be
precomputed as a fixed matrix. `chg` cannot, because it is a running total over
the whole sequence, and neither can `mot`, which depends on the identity of the
neighbouring residue.

`hyd` and `ox` export as a `[L, 21]` additive logit matrix, which is exactly
what official ProteinMPNN already reads through `--bias_by_res_jsonl`. The
consumer needs no code change at all, and the package installs with numpy alone.

`chg` and `mot` need a patched decode loop. The charge band is measured on the
sequence being decoded, and whether `G` at position *i+1* is a liability depends
on which residue was placed at *i*. Neither quantity exists before decoding
starts, so neither can be fixed in advance.

The best measured pair is `hyd` + `mot`, one term from each part. It scored
1.987, against 2.035 for all four terms at a third of the weight, and with a tie
band of 0.048 those two scores tie, so four terms give no measurable improvement
over two. The two terms in that pair come from opposite parts. The bias file on
its own provides `hyd` + `ox`, and that pair has not been measured in
isolation.

That determines whether the bias file alone is sufficient for a given
application.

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
    --out-dir ~/.cache/nudgempnn/esm2              # ~2.6 GB of float32 weights

nudgempnn bias --pdb design.pdb --design-chain B \
    --terms esm \
    --format proteinmpnn --out bias_by_res.jsonl
```

The converter runs once, to read the published checkpoint. Torch is not required here. `$NUDGEMPNN_ESM2_DIR` overrides where the `.npz` is looked
for.

`esm` is fixed before decoding starts, so it exports into a bias file like `hyd`
and `ox`. It is not computed from the backbone alone. The profile is a
**masked-marginal** estimate over the sequence the backbone arrives with:
position *i* is masked, ESM-2 predicts it from the rest, and the result becomes
row *i*. That is *L* forward passes per backbone, not per sampled sequence.

In Python, with the profile computed once and reused across samples:

```python
from nudgempnn import axes_for_terms
from nudgempnn.esm import esm_profile

profile = esm_profile(binder_sequence)        # [L, 20], centred and floored
axes = axes_for_terms(["hyd", "esm"],
                      weights={"esm": 0.3},   # the tested weight
                      esm_kwargs={"profile": profile})
```

Importing `nudgempnn` never imports jax. `nudgempnn.esm` is imported only when
the term is requested, and `esm_axis` at weight 0 runs no model.

## Your own profile

`profile` mode takes any per-position matrix: a PSSM, an MSA frequency table,
another language model. `esm` uses this mode. The axis adds
`weight * mask[i] * profile[i, a]` to the logits, one row per designed position.

```python
import numpy as np
from nudgempnn import BiasAxis, axes_for_terms, bias_from_pdb

profile = np.load("pssm.npy")                  # [L, 20], ARNDCQEGHILKMFPSTWYV
profile -= profile.mean(axis=1, keepdims=True)
profile = np.maximum(profile, -8.0)

axis = BiasAxis(mode="profile", profile=profile, weight=1.0, mask="all",
                label="pssm")
result = bias_from_pdb("design.pdb", "B",
                       axes_for_terms(["hyd", "ox"]) + [axis])
```

Four rules:

- **Order the columns `ARNDCQEGHILKMFPSTWYV`**, the AlphaFold 20. Export
  permutes them for ProteinMPNN. The wrong order runs anyway and biases the
  wrong residue at every position.
- **A high entry encourages that residue.** The other modes penalise. This one
  rewards.
- **Centre each row, then floor it.** A per-position constant cancels in the
  softmax but misstates the bias to anyone reading the matrix. Raw
  log-probabilities reach -20, which at a weight of a few outvotes every other
  axis. `esm_profile` does both, flooring at -8.
- **Pass `mask="all"`.** `BiasAxis` defaults to `exposed_non_interface`, which
  keeps the profile on the exposed non-interface surface only.

The matrix is fixed before decoding, so it exports into a bias file like `hyd`
and `ox`. Its row count must match the designed chain. No profile ships with the
package, and your own profile has no tested weight.

## Install

```bash
pip install nudgeMPNN                 # the bias file: numpy only
pip install 'nudgeMPNN[sampler]'      # adds the patched sampler: jax, dm-haiku
pip install 'nudgeMPNN[esm]'          # adds the esm term: jax
pip install 'nudgeMPNN[esm-convert]'  # the weight converter: torch, fair-esm
```

### Sampler installation ("chg" + "mot")
The patched sampler also needs JAX and ColabDesign:

```bash
pip install '.[sampler]'      # adds the patched sampler: jax, dm-haiku
pip install git+https://github.com/sokrypton/ColabDesign.git
```

The esm term is two environments:

- `esm`: use wherever designs run, every time you write a bias file with esm.
- `esm-convert`: use once, wherever torch lives, to convert the published
  checkpoint.

A design container ships jax and no torch, which is why the converter stands
apart. `tests/cross_env_check.py` holds the jax port to the torch model across
the two.

Python 3.9 or newer. The bias file runs on numpy alone, with no JAX,
ColabDesign, PyRosetta or GPU anywhere in the path.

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


## For ProteinDJ and other pipelines

[ProteinDJ](https://github.com/HardyLaboratory/proteindj) runs fold design,
sequence design, structure prediction and analysis, and its sequence-design
stage is ProteinMPNN or Full-Atom MPNN. The bias file is added to that stage as
one extra process. Write the bias file from the backbone, then add
`--bias_by_res_jsonl` to the ProteinMPNN call that is already there. ProteinMPNN
is unmodified, and there are no new weights and no new model.

The patched sampler would require replacing the ProteinMPNN sampler, which is a
substantially larger change, so start with the bias file.

Full-Atom MPNN is a different codebase, and it has not been checked for a bias
input.

## Three common errors

### The residue order

Official ProteinMPNN indexes `ACDEFGHIKLMNPQRSTVWYX`. ColabDesign's `bias` input
uses AlphaFold order, `ARNDCQEGHILKMFPSTWYVX`. A matrix in the wrong order still
runs: it has the correct shape, so no error is raised. It biases the wrong
residue at every position. Index 1 is cysteine in one order and arginine in the
other, so a penalty intended for arginine is applied to cysteine.

A wrong-order matrix cannot be detected. Both orders are the same width, and a
row of floats carries no label, which is why the package does not expose that
choice to the caller. The permutation is determined by `--format`, so the
command line cannot select the wrong one. If you build a matrix yourself, go
through `nudgempnn.alphabet.af_to_mpnn`, which does check the `alphabet` string
you give it: anything that is not a permutation of the 21 columns raises.
`tests/test_alphabet.py` runs first in the suite, and it pins the whole
permutation as a literal.

### Add to ColabDesign's bias matrix, do not replace it

`prep_inputs` writes two other things into that same matrix. `omit_AAs` goes in
as `-1e6`, the fixed-position pins go in as `+1e7`, and replacing the matrix
removes both, with an omitted residue reappearing as the only symptom. A bias of
a few logit units cannot overcome either value, so adding is safe.

### Check the row counts line up

A bias file is a list of rows, and ProteinMPNN matches them to residues by
position. This parser and ProteinMPNN's must agree on how many residues a chain
has, because if they disagree then every row after the disagreement biases the
wrong position.

`nudgempnn bias` prints the residues per chain for exactly this reason, so
compare them against ProteinMPNN's own parse before relying on a run. A residue
missing N, CA or C has no usable geometry. It still gets a row, and that row is
zero, because dropping the residue would shift everything after it.

The `<pdb name>` key must match the name ProteinMPNN gives the structure, which
is the filename without its extension. `--name` overrides it.

## The scale is the same in both codebases

Official ProteinMPNN computes `softmax(logits/T + bias/T)`, while ColabDesign
computes `softmax((logits + bias)/T)`. Those are the same expression, so a bias
in logit units means the same thing in either codebase, at any sampling
temperature. No rescaling.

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
- A `profile` of your own has no tested weight. See [your own
  profile](#your-own-profile).

## Licence

MIT. The vendored ColabDesign sampler keeps its own notice, which is in
`LICENSE`. ProteinMPNN is not redistributed here.
