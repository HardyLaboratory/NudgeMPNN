# NudgeMPNN

A developability bias for ProteinMPNN. **ProteinMPNN itself is unmodified and
unretrained.**

Binder design pipelines hallucinate a backbone. ProteinMPNN then writes the
sequence. It changes a median 63.4% of the residues. Any property that depends
on which residue sits where is lost at that step.

Backbone design sets the shape. ProteinMPNN sets the composition. NudgeMPNN adds
terms to ProteinMPNN's output logits. It computes those terms from the backbone
coordinates. The inputs are the burial count, a soft surface-exposure
membership, and a soft cross-chain contact probability. All three change with the
structure.

**This is a Python package with a command line.** Read a PDB, write a bias file.
Nothing is retrained, so there are no weights to ship.


## Terms

| term | bias against | weight | requirements |
|---|---|---|---|
| `hyd` | apolar residues on the exposed surface, away from the interface | 3.0 logit units | static matrix |
| `ox` | methionine and tryptophan where they are exposed | 3.0 logit units | static matrix |
| `chg` | net charge outside -2 to +2 e | 1.0 logit units | needs the sampler |
| `mot` | `NG`/`NS`/`NT`, `DG`/`DP`, and `N`-X-`S`/`T` sequons | 2.0 logit units | needs the sampler |

Those are the weights each term was validated at. Each was measured on its own.
The control was one shared decode of the same 624 backbones.

| term | what it encourages | weight | requirements |
|---|---|---|---|
| `esm` | what ESM-2 expects at each position | **unmeasured** | needs the esm extra |

`esm` was not in that screen. So `--terms esm` without `--weight esm=...` is
refused rather than guessed. See [the ESM-2 term](#esm-2-term) below.

`hyd` is masked to the **exposed non-interface** surface. That masking matters.
Hydrophobicity is wanted where binding buries it. It is unwanted everywhere
else. The hydrophobic effect drives interface affinity. Exposed hydrophobic
patches away from the binding site drive aggregation. BindCraft's own
`Surface_Hydrophobicity` filter does not make this distinction. It is computed on
the binder chain split out alone, so the interface face counts as "surface".
Minimising it therefore strips the interface too. At weight 1.0, interface
hydrophobicity fell 12.4 points. The confidence interval excluded zero.

## The two parts

NudgeMPNN has two parts. You can use either one. `hyd` and `ox` are the
lightweight pair.

| term | a single-residue property? | can be a fixed matrix? |
|---|---|---|
| `hyd` | yes | **yes** |
| `ox` | yes | **yes** |
| `chg` | no, a whole-sequence running total | no |
| `mot` | no, depends on the neighbouring residue | no |

**The bias file is a drop-in.** It needs no code change in the consumer. `hyd`
and `ox` export as a `[L, 21]` additive logit matrix. Official ProteinMPNN
already reads exactly that through `--bias_by_res_jsonl`. It installs with numpy
alone.

**`chg` and `mot` need a patched decode loop.** The charge band is measured on
the sequence being decoded. Whether `G` at position *i+1* is a liability depends
on what landed at *i*. Neither quantity exists before decoding starts. So
neither can be a matrix fixed in advance.

**The best measured pair is `hyd` + `mot`.** It takes one term from each part.
`hyd`+`mot` scored 1.987. All four terms at a third of the weight scored 2.035.
The tie band is 0.048, so those two scores tie. Four terms buy nothing
measurable over two. The two that win sit on opposite sides of the split. The
bias file on its own gives you `hyd`+`ox`. That pair has not been measured in
isolation.

That decides whether the bias file alone is enough for what you are doing.

## ESM-2 term

`esm` asks a protein language model what belongs at each position. That
preference is added to ProteinMPNN's logits. ESM-2 is **not** retrained, and
ProteinMPNN is still untouched. This is one more additive bias.

```bash
pip install 'nudgeMPNN[esm]'                       # jax; no haiku, no ColabDesign
pip install 'nudgeMPNN[esm-convert]'               # torch + fair-esm, once
python -m nudgempnn.esm.convert --model esm2_t33_650M_UR50D \
    --out-dir ~/.cache/nudgempnn/esm2              # ~2.6 GB of float32 weights

nudgempnn bias --pdb design.pdb --design-chain B \
    --terms hyd,ox,esm --weight esm=1.0 \
    --format proteinmpnn --out bias_by_res.jsonl
```

The converter runs once, to read the published checkpoint. Nothing at bias time
wants torch. `$NUDGEMPNN_ESM2_DIR` overrides where the `.npz` is looked for.

`esm` is fixed before decoding starts. So it exports into a bias file, like
`hyd` and `ox`. It is not computed from the backbone alone. The profile is a
**masked-marginal** estimate over the sequence the backbone arrives with.
Position *i* is masked. ESM-2 predicts it from the rest. The result becomes row
*i*. That is *L* forward passes per backbone, not per sampled sequence.

In Python, with the profile computed once and reused across samples:

```python
from nudgempnn import axes_for_terms
from nudgempnn.esm import esm_profile

profile = esm_profile(binder_sequence)        # [L, 20], centred and floored
axes = axes_for_terms(["hyd", "ox", "esm"],
                      weights={"esm": 1.0},
                      esm_kwargs={"profile": profile})
```

Importing `nudgempnn` never imports jax. `nudgempnn.esm` is reached only when
the term is asked for. `esm_axis` at weight 0 runs no model at all.

## Install

```bash
pip install nudgeMPNN                 # the bias file: numpy only
pip install 'nudgeMPNN[sampler]'      # adds the patched sampler: jax, dm-haiku
pip install 'nudgeMPNN[esm]'          # adds the esm term: jax
```

The patched sampler also needs ColabDesign, which has no PyPI release:

```bash
pip install git+https://github.com/sokrypton/ColabDesign.git
```

Python 3.9 or newer. The bias file needs no JAX, no ColabDesign, no PyRosetta
and no GPU.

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

That is the whole integration. The file it writes looks like this:

```
{"<pdb name>": {"<chain letter>": [[21 floats], ... one row per residue]}}
```

`--design-chain` is the chain whose sequence is being designed. Every other
chain in the file is treated as the target. Those chains are used to locate the
interface. Override them with `--target-chain`, or pass `--monomer` for none.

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

## Terms through the patched sampler

```bash
nudgempnn sample --pdb design.pdb --design-chain B \
    --terms hyd,ox,chg,mot --num 8 --control --out designs.fasta
```

`--control` samples the same backbone with every term off. You get an
equal-budget comparison, not a single reference sequence.

## For ProteinDJ and other pipelines

[ProteinDJ](https://github.com/PapenfussLab/proteindj) runs fold design,
sequence design, structure prediction and analysis. Its sequence-design stage is
ProteinMPNN or Full-Atom MPNN. **The bias file drops into that stage as one
extra process.** Write the bias file from the backbone. Add
`--bias_by_res_jsonl` to the ProteinMPNN call that is already there. No change
to ProteinMPNN, no new weights, no new model.

The patched sampler would mean replacing the ProteinMPNN sampler. That is a much
larger ask. Start with the bias file.

Full-Atom MPNN is a different codebase. It has not been checked for a bias
input.

## Three things that will bite you

### The residue order

Official ProteinMPNN indexes `ACDEFGHIKLMNPQRSTVWYX`. ColabDesign's `bias` input
uses AlphaFold order, `ARNDCQEGHILKMFPSTWYVX`. A matrix in the wrong order still
runs. It has the right shape, so nothing complains. It biases the wrong
residues. Index 1 is cysteine in one order and arginine in the other. A penalty
meant for arginine lands on cysteine.

A wrong-order matrix cannot be detected. Both orders are the same width, and a
row of floats carries no label. So the package never hands the choice to a
caller. `--format` owns the permutation, and the command line cannot get it
wrong. If you build a matrix yourself, go through
`nudgempnn.alphabet.af_to_mpnn`. That function does check the `alphabet` string
you give it. Anything that is not a permutation of the 21 columns raises.
`tests/test_alphabet.py` runs first in the suite. It pins the whole permutation
as a literal.

### Add to ColabDesign's bias matrix, do not replace it

`prep_inputs` writes two other things into that same matrix. `omit_AAs` goes in
as `-1e6`. The fixed-position pins go in as `+1e7`. Replacing the matrix drops
both. The only symptom is an omitted residue quietly reappearing. A bias of a
few logit units cannot outvote either value, so adding is safe.

### Check the row counts line up

A bias file is a list of rows. ProteinMPNN matches them to residues by position.
This parser and ProteinMPNN's must agree on how many residues a chain has. If
they disagree, every row after the disagreement biases the wrong position.

`nudgempnn bias` prints the residues per chain for exactly this reason. Compare
them against ProteinMPNN's own parse before trusting a run. A residue missing N,
CA or C has no usable geometry. It still gets a row, and that row is zero.
Dropping it would shift everything after it.

The `<pdb name>` key must match the name ProteinMPNN gives the structure. That
is the filename without its extension. `--name` overrides it.

## The scale is the same in both codebases

Official ProteinMPNN computes `softmax(logits/T + bias/T)`. ColabDesign computes
`softmax((logits + bias)/T)`. Those are the same expression. A bias in logit
units means the same thing in either codebase, at any sampling temperature. No
rescaling.

## What to check on the output

```bash
nudgempnn score --seq MKWLLEAVRKSGMWDNGTKEEL
```

That reports net charge in e, the isoelectric point, the exposed-prone
methionine and tryptophan count, and the three motif counts. Run it on the
designs from the biased and unbiased decodes. Compare the distributions.
**Always compare against an equal-budget unbiased draw, never against a single
sequence.** A best-of-round statistic hides a collapsing distribution completely.

`nudgempnn bias --report report.tsv` writes a row per residue. Each row gives the
burial count, soft exposure and soft interface membership. It also gives the
largest penalty in that row, with the residue the penalty discourages.

## Known gaps

- **PDB only.** mmCIF is not read, and AlphaFold 3 and Boltz write it. Convert
  first: `gemmi convert in.cif out.pdb`.
- `hyd` + `ox` has not been measured as a pair in isolation. See the note above.
- The isoelectric-point term (`repel_band` mode) is in the library. It is not one
  of the four validated terms.
- `profile` mode takes a per-position preference matrix. No profile ships with
  the package. Supply your own, from a PSSM or a language model.

## Related, and what did not work

A **learned** per-position bias makes designs worse every round. It is updated
from design scores, round by round. On one target, 432 sequences under a learned
bias gave a best pDockQ 0.0109 **worse** than 53 unbiased sequences. That cost
8.2x the compute. The sampled mean fell every round. ProteinMPNN already picks
residues that make a backbone fold confidently. Predictor-confidence objectives
have no orthogonal binding signal to win back what a log-odds update costs.
**Selecting works. Steering a learned bias does not.** The fixed,
physically-motivated bias in this package is a different thing. It is the one
that was measured to help.

## Licence

MIT. The vendored ColabDesign sampler keeps its own notice; see `LICENSE`.
ProteinMPNN is not redistributed here.
