# nudgeMPNN

A developability bias for ProteinMPNN. **ProteinMPNN itself is unmodified and
unretrained.**

Protein binder design pipelines hallucinate a backbone and then let ProteinMPNN
write the sequence. ProteinMPNN changes a median 63.4% of the residues, so any
property that follows from *which residue is where* does not survive from the
backbone stage to the delivered design. Measured backbone-to-ProteinMPNN
correlations are +0.31 for aggregation-prone surface patches, but **-0.07 for
surface hydrophobicity, -0.16 for net charge and +0.18 for liability motifs**.

Backbone design is the hook for shape. ProteinMPNN is the hook for composition.
This is the composition side: four developability terms added to ProteinMPNN's
output logits.

## What it is, concretely

**Not a weight file.** Nothing is retrained, so there are no weights to ship.
(That is the difference from MPNNsol, which *is* retrained ProteinMPNN weights.)

**Not one static JSON either.** The bias is computed from the backbone
coordinates — a burial count, a soft surface-exposure membership and a soft
cross-chain contact probability, all of which change with the structure. A JSON
file is what the tool **writes**, not what it **is**.

**It is a Python package with a command line.** Read a PDB, write a bias file.
The same shape as the ipSAE scripts: no training, no new weights, no GPU.

## The four terms

| term | what it discourages | weight | tier |
|---|---|---|---|
| `hyd` | apolar residues on the exposed surface, away from the interface | 3.0 logit units | static matrix |
| `ox` | methionine and tryptophan where they are exposed | 3.0 logit units | static matrix |
| `chg` | net charge outside -2 to +2 e | 1.0 logit units | needs the sampler |
| `mot` | `NG`/`NS`/`NT`, `DG`/`DP`, and `N`-X-`S`/`T` sequons | 2.0 logit units | needs the sampler |

Those are the weights each term was validated at on its own, against the same
shared control decode of the same 624 backbones.

A fifth term, `esm`, is available and is **not** one of those four:

| term | what it encourages | weight | tier |
|---|---|---|---|
| `esm` | what ESM-2 expects at each position | **unmeasured** | needs the esm extra |

It was not in that screen, so there is no weight to default to and
`--terms esm` without `--weight esm=...` is refused rather than guessed. It is
also the only term that encourages rather than discourages: a profile states
what is wanted. See [the ESM-2 term](#the-esm-2-term) below.

`hyd` is masked to the **exposed non-interface** surface, and that masking is
not a detail. Hydrophobicity is wanted exactly where it gets buried on binding
and unwanted everywhere else: the hydrophobic effect is the dominant driver of
interface affinity, while exposed hydrophobic patches away from the binding site
drive aggregation. BindCraft's own `Surface_Hydrophobicity` filter does not make
this distinction — it is computed on the binder chain split out alone, so the
interface face counts as "surface". Minimising it therefore strips the
interface too: measured at weight 1.0, interface hydrophobicity fell 12.4
points with a confidence interval excluding zero.

## Two tiers, and why the split is forced

| term | a single-residue property? | can be a fixed matrix? |
|---|---|---|
| `hyd` | yes | **yes** |
| `ox` | yes | **yes** |
| `chg` | no — a whole-sequence running total | no |
| `mot` | no — depends on the neighbouring residue | no |

**Tier 1 is a drop-in. No code change in the consumer.** `hyd` and `ox` export
as a `[L, 21]` additive logit matrix, and official ProteinMPNN already accepts
exactly that through `--bias_by_res_jsonl`. Installs with numpy alone.

**Tier 2 needs a patched decode loop.** The charge band is measured on the
sequence being decoded, and whether `G` at position *i+1* is a liability depends
on what landed at *i*. Neither quantity exists before decoding starts, so
neither can be a matrix fixed in advance.

### Be aware of what the split costs

**The best measured two-term combination is `hyd` + `mot` — one term from each
tier.** `hyd`+`mot` scored 1.987 against 2.035 for all four terms at a third
weight, a tie inside the 0.048 tie band. So four terms buy nothing measurable
over two, but the two that win straddle the tiers. Tier 1 on its own gives you
`hyd`+`ox`, which has not been measured as a pair in isolation.

This is stated here rather than buried, because it decides whether Tier 1 alone
is enough for what you are doing.

## The ESM-2 term

`esm` asks a protein language model what belongs at each position and adds that
preference to ProteinMPNN's logits. ESM-2 is **not** retrained and ProteinMPNN
is still untouched; this is one more additive bias.

```bash
pip install 'nudgeMPNN[esm]'                       # jax; no haiku, no ColabDesign
pip install 'nudgeMPNN[esm-convert]'               # torch + fair-esm, once
python -m nudgempnn.esm.convert --model esm2_t33_650M_UR50D \
    --out-dir ~/.cache/nudgempnn/esm2              # ~2.6 GB of float32 weights

nudgempnn bias --pdb design.pdb --design-chain B \
    --terms hyd,ox,esm --weight esm=1.0 \
    --format proteinmpnn --out bias_by_res.jsonl
```

The converter is needed once, to read the published checkpoint; nothing at bias
time wants torch. `$NUDGEMPNN_ESM2_DIR` overrides where the `.npz` is looked
for.

`esm` is a profile fixed before decoding starts, so it exports into a bias file
like `hyd` and `ox` — but it is not computed from the backbone alone, which is
why it is its own tier. The profile is a **masked-marginal** estimate over the
sequence the backbone arrives with: position *i* is masked, ESM-2 predicts it
from the rest, and the result becomes row *i*. That is *L* forward passes once
per backbone, not per sampled sequence.

**Read the limits before reading a result off it.** The conditioning context is
wrong by construction — ProteinMPNN replaces a median 63.4% of residues, so by
the end of decoding most of the context the profile assumed is gone. A
masked-marginal profile is also 20 independent numbers per position, so it
cannot express "R here only if D is there", which is most of what a language
model knows about a fold. A positive result means the bias raised PLL; a null
means this *marginal, fixed-context* form of ESM-2 preference did not move it.
Neither licenses a claim about naturalness terms in general.
`src/nudgempnn/esm/profile.py` says this at more length.

In Python, with the profile computed once and reused across samples:

```python
from nudgempnn import axes_for_terms
from nudgempnn.esm import esm_profile

profile = esm_profile(binder_sequence)        # [L, 20], centred and floored
axes = axes_for_terms(["hyd", "ox", "esm"],
                      weights={"esm": 1.0},
                      esm_kwargs={"profile": profile})
```

Importing `nudgempnn` never imports jax: `nudgempnn.esm` is reached only when
the term is asked for, and `esm_axis` at weight 0 runs no model at all.

## Install

```bash
pip install nudgeMPNN                 # Tier 1: numpy only
pip install 'nudgeMPNN[sampler]'      # Tier 2: adds jax and dm-haiku
pip install 'nudgeMPNN[esm]'          # Tier 3: adds jax, for the esm term
```

Tier 2 also needs ColabDesign, which has no PyPI release:

```bash
pip install git+https://github.com/sokrypton/ColabDesign.git
```

Python 3.9 or newer. Tier 1 needs no JAX, no ColabDesign, no PyRosetta and no
GPU.

## Use it with official ProteinMPNN

```bash
nudgempnn bias \
    --pdb design.pdb --design-chain B --terms hyd,ox \
    --format proteinmpnn --out bias_by_res.jsonl

python protein_mpnn_run.py \
    --pdb_path design.pdb --pdb_path_chains B \
    --bias_by_res_jsonl bias_by_res.jsonl \
    --out_folder out --num_seq_per_target 8
```

That is the whole integration. The file it writes is

```
{"<pdb name>": {"<chain letter>": [[21 floats], ... one row per residue]}}
```

`--design-chain` is the chain whose sequence is being designed. Every other
chain in the file is treated as the target and used to locate the interface;
override with `--target-chain`, or pass `--monomer` for none.

## Use it with ColabDesign

```python
import numpy as np
from nudgempnn import axes_for_terms, bias_from_pdb

result = bias_from_pdb("design.pdb", "B", axes_for_terms(["hyd", "ox"]))

mpnn_model.prep_inputs(pdb_filename="design.pdb", chain="A,B", fix_pos="A")
# ADD to the matrix, never replace it -- see the trap below
mpnn_model._inputs["bias"][-len(result):] += result.matrix
```

Or let the package install it, which also handles `fix_pos`:

```python
from nudgempnn.sampler import apply_composition_bias
apply_composition_bias(mpnn_model, axes_for_terms(["hyd", "ox"]), design_len=76)
```

## All four terms, through the patched sampler

```bash
nudgempnn sample --pdb design.pdb --design-chain B \
    --terms hyd,ox,chg,mot --num 8 --control --out designs.fasta
```

`--control` samples the same backbone with every term off, so you have an
equal-budget comparison rather than a single reference sequence.

## For ProteinDJ and other pipelines

[ProteinDJ](https://github.com/PapenfussLab/proteindj) runs fold design,
sequence design, structure prediction and analysis, and its sequence-design
stage is ProteinMPNN or Full-Atom MPNN. **Tier 1 drops into that stage as one
extra process**: write the bias file from the backbone, add
`--bias_by_res_jsonl` to the ProteinMPNN call that is already there. No change
to ProteinMPNN, no new weights, no new model.

Tier 2 would mean replacing the ProteinMPNN sampler, which is a much larger
ask. Start with Tier 1.

Full-Atom MPNN is a different codebase and has not been checked for a bias
input.

## Three things that will bite you

### The residue order

Official ProteinMPNN indexes `ACDEFGHIKLMNPQRSTVWYX`. ColabDesign's `bias`
input is AlphaFold order, `ARNDCQEGHILKMFPSTWYVX`. Hand a matrix to the wrong
one and **it still runs, still has a plausible shape, and biases the wrong
residues** — index 1 is cysteine in one order and arginine in the other, so a
penalty meant for arginine lands on cysteine. Nothing downstream can detect it.

`--format` owns the permutation, so this cannot go wrong through the command
line. If you build a matrix yourself, go through `nudgempnn.alphabet.af_to_mpnn`.
`tests/test_alphabet.py` is the first test in the suite and pins the whole
permutation as a literal.

### Add to ColabDesign's bias matrix, do not replace it

`prep_inputs` writes two other things into that same matrix: `omit_AAs` as
`-1e6` and the fixed-position pins as `+1e7`. Replacing it drops both, and the
only symptom is an omitted residue quietly reappearing. A bias of a few logit
units cannot outvote either, so adding is safe.

### Check the row counts line up

A bias file is a list of rows, and ProteinMPNN matches them to residues by
position. If this parser and ProteinMPNN's disagree about how many residues a
chain has, every row after the disagreement biases the wrong position.

`nudgempnn bias` prints the residues per chain for exactly this reason. Compare
them against ProteinMPNN's own parse before trusting a run. A residue missing N,
CA or C has no usable geometry; it still gets a row, and that row is zero,
because dropping it would shift everything after it.

The `<pdb name>` key must match the name ProteinMPNN gives the structure, which
is the filename without its extension. `--name` overrides it.

## The scale is the same in both codebases

Official ProteinMPNN computes `softmax(logits/T + bias/T)`; ColabDesign computes
`softmax((logits + bias)/T)`. Those are the same expression, so a bias in logit
units means the same thing in either, at any sampling temperature. No rescaling.

## What to check on the output

```bash
nudgempnn score --seq MKWLLEAVRKSGMWDNGTKEEL
```

reports net charge in e, the isoelectric point, the exposed-prone methionine and
tryptophan count, and the three motif counts. Run it on the designs the biased
and unbiased decodes produced and compare the distributions — **always against
an equal-budget unbiased draw, never against a single sequence.** A
best-of-round statistic hides a collapsing distribution completely.

`nudgempnn bias --report report.tsv` writes a row per residue: its burial count,
soft exposure, soft interface membership, and the largest penalty in its row
with the residue that penalty discourages.

## Known gaps

- **PDB only.** mmCIF, which AlphaFold 3 and Boltz write, is not read. Convert
  first: `gemmi convert in.cif out.pdb`.
- `hyd` + `ox` has not been measured as a pair in isolation; see the tier note
  above.
- The isoelectric-point term (`repel_band` mode) is available in the library but
  is not one of the four validated terms.
- `profile` mode takes a per-position preference matrix, but no profile ships
  with the package. Supply your own, from a PSSM or a language model.

## Related, and what did not work

Steering ProteinMPNN with a **learned** per-position bias, updated from design
scores round by round, makes designs worse every round. On one target, 432
sequences under a learned bias gave a best pDockQ 0.0109 **worse** than 53
unbiased sequences, for 8.2x the compute, and the sampled mean fell every round.
ProteinMPNN already picks residues that make a backbone fold confidently, and
predictor-confidence objectives have no orthogonal binding signal to win back
what a log-odds update costs. **Selecting works; steering a learned bias does
not.** The fixed, physically-motivated bias in this package is a different
thing, and the one that was measured to help.

## Licence

MIT. The vendored ColabDesign sampler keeps its own notice; see `LICENSE`.
ProteinMPNN is not redistributed here.
