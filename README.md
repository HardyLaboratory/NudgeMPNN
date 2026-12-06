# NudgeMPNN

A developability bias for ProteinMPNN. **ProteinMPNN itself is unmodified and
has not been retrained.**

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


## Terms

Five terms and the weight default.

| term | what it biases | weight | requirements |
|---|---|---|---|
| `hyd` | against apolar residues on the exposed surface, away from the interface | 3.0 logit units | static matrix |
| `ox` | against methionine and tryptophan where they are exposed | 3.0 logit units | static matrix |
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

## ESM-2 term

`esm` adds ESM-2's per-position amino-acid preference to ProteinMPNN's logits.
ESM-2 is **not** retrained, ProteinMPNN is still unmodified, and this is one
more additive bias.

```bash
pip install 'nudgeMPNN[esm]'                       # jax; no haiku, no ColabDesign
pip install 'nudgeMPNN[esm-convert]'               # torch + fair-esm, once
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

The patched sampler also needs ColabDesign, which has no PyPI release:

```bash
pip install git+https://github.com/sokrypton/ColabDesign.git
```

The esm term is two environments, on purpose:

- `esm`: use wherever designs run, every time you write a bias file with esm.
- `esm-convert`: use once, wherever torch lives, to convert the published
  checkpoint.

A design container ships jax and no torch, which is why the converter stands
apart. `tests/cross_env_check.py` holds the jax port to the torch model across
the two.

Python 3.9 or newer. The bias file runs on numpy alone, with no JAX,
ColabDesign, PyRosetta or GPU anywhere in the path.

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
chain in the file is treated as the target, and those chains are used to locate
the interface. Override them with `--target-chain`, or pass `--monomer` for
none.

## Use it with ColabDesign

```python
import numpy as np
from nudgempnn import axes_for_terms, bias_from_pdb

result = bias_from_pdb("design.pdb", "B", axes_for_terms(["hyd", "ox"]))

mpnn_model.prep_inputs(pdb_filename="design.pdb", chain="A,B", fix_pos="A")
# ADD to the matrix, never replace it -- see the errors section below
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

`--control` samples the same backbone with every term off, which produces an
unbiased draw at the same sample budget for comparison.

## For ProteinDJ and other pipelines

[ProteinDJ](https://github.com/PapenfussLab/proteindj) runs fold design,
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

## What to check on the output

```bash
nudgempnn score --seq MKWLLEAVRKSGMWDNGTKEEL
```

That reports net charge in e, the isoelectric point, the exposed-prone
methionine and tryptophan count, and the three motif counts. Run it on both
decodes, biased and unbiased, then compare the distributions.
**Always compare against an equal-budget unbiased draw**, because a
best-of-round statistic hides a collapsing distribution completely.

`nudgempnn bias --report report.tsv` writes a row per residue. Each row gives
the burial count, soft exposure and soft interface membership, along with the
largest penalty in that row and the residue that penalty discourages.

## Known gaps

- PDB only. mmCIF is not read, and AlphaFold 3 and Boltz both write it, so
  convert first: `gemmi convert in.cif out.pdb`.
- `hyd` + `ox` has not been measured as a pair in isolation. See the note above.
- The isoelectric-point term (`repel_band` mode) is in the library, but it is
  not one of the four validated terms.
- A `profile` of your own has no tested weight. See [your own
  profile](#your-own-profile).

## Related, and what did not work

A **learned** per-position bias, updated from design scores round by round,
makes designs worse every round. On one target, 432 sequences under a learned
bias gave a best pDockQ 0.0109 **worse** than 53 unbiased sequences, at 8.2x the
compute, and the sampled mean fell every round. ProteinMPNN already picks
residues that make a backbone fold confidently, so predictor-confidence
objectives provide no orthogonal binding signal to offset the loss introduced by
a log-odds update. Selection from an unbiased draw remains effective. Updating
the bias from design scores does not. The fixed, physically-motivated bias in
this package is computed from the backbone and never updated from a score, and
it is the one that was measured to help.

## Licence

MIT. The vendored ColabDesign sampler keeps its own notice, which is in
`LICENSE`. ProteinMPNN is not redistributed here.
