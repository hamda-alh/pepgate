# PepGate

PepGate takes a cyclic peptide and ranks the backbone modifications you could
make to it (N-methylation, Cα stereoinversion, or both) by how much each one is
predicted to change PAMPA permeability. It also says whether any of them is
worth doing at all.

## Install

```bash
conda create -n pepgate python=3.11 -y && conda activate pepgate
pip install torch torch_geometric rdkit scikit-learn scipy pandas numpy
```

## Use

```bash
python main.py rank --smiles "CC(C)C[C@@H]1NC(=O)..." --pampa -6.2
```

```
PepGate — single-residue backbone edit ranking

Parent     CC(C)C[C@@H]1NC(=O)[C@@H](CC(C)C)NC(=O)...
           measured PAMPA -6.20
Model      delta_antisym_identity_seed0
Candidates 16 single-residue backbone edits

 Rank  Residue Modification  Predicted ΔPAMPA  Predicted PAMPA
    1        3   N-Me + L↔D            +0.349           -5.851
    2        2   N-Me + L↔D            +0.340           -5.860
    3        3         N-Me            +0.333           -5.867

Recommendation
  N-methylation + stereoinversion at residue 3 (+0.349 log units)
  CC(C)C[C@@H]1NC(=O)[C@@H](CC(C)C)NC(=O)[C@H](CC(C)C)N(C)C(=O)...
```

If you leave out `--pampa` you still get ΔPAMPA, just no absolute number.
Run `python main.py rank --help` for the rest (`--id`, `--top`, `--csv`, `--model`).

## Reproduce

```bash
python pipeline/prepare.py          # curate data, build pairs, freeze splits
python pipeline/checks.py           # integrity checks
python pipeline/baselines.py        # non-neural baselines
JOBS=8 bash pipeline/run_grid.sh    # 3 models x 2 splits x 5 seeds
python pipeline/evaluate.py         # result tables
python pipeline/enumerate_edits.py  # tool validation
```

Pass `--test` to `evaluate.py` to unseal the test pools. Only once, at the end.

## Layout

```
src/        monomers  data  splits  graph  model  train  metrics  baselines  edits
pipeline/   prepare  checks  baselines  train  evaluate  enumerate_edits  run_grid.sh
notebooks/  audit  results
main.py     the ranking tool
notes/      decisions.md, every design choice and why
```

## Task

We predict `ΔPAMPA = PAMPA(child) - PAMPA(parent)` for two peptides that differ
at exactly one monomer. Training on the difference instead of two separate
absolute values cancels the offset between studies, and it matches the question
a chemist is actually asking.

Data is CycPeptMPDB, PAMPA only, fully cyclic peptides: 4,225 peptides and
23,988 pairs. A pair has to come from one study and one chain length, and the
sequences are aligned over cyclic rotations. Townsend 2020 is 72% of the pairs.

## Splits

80/10/10 by molecule. Test stays sealed until the method is fixed.

| | split by | pools | train pairs | val pools |
|---|---|---|---:|---:|
| A | molecular identity, random | parent from train, candidates held out | 15,362 | 1,100 |
| B | Butina scaffold clusters (0.4) | parent and candidates both held out | 19,198 | 300 |

## Models

| name | what it is |
|---|---|
| `zero` | always predict no change |
| `edit_mean` | average Δ for that kind of edit |
| `matched_pair` | matched molecular pair lookup on the exact token swap |
| `fp_ridge`, `fp_rf` | Morgan fingerprint difference, Ridge or Random Forest |
| `absolute` | GINE on one molecule, Δ by subtracting afterwards |
| `delta_concat` | shared GINE encoder, head reads `[h_P, h_C, h_C-h_P]` |
| `delta_antisym` | same, but `g(P,C) = ½[q(P,C) - q(C,P)]`, so reversing a pair flips the sign exactly |

The three neural models share one encoder, so what differs is the objective.

## Evaluation

- **Pair level**: MAE, RMSE, R², Spearman, sign accuracy
- **Decision level**: forced and optional edit policies on the frozen pools, with
  mean gain, improvement rate, worsening rate, and regret against an oracle
- **Reference points**: uniform random choice and the oracle, on every pool
- **Breakdowns**: by edit type, source, and chain length
- **Uncertainty**: SD over 5 seeds for training noise, cluster bootstrap over
  parents for sampling noise. Reported separately

## TODO

**Before the results are final**
- [ ] finish the 30-run grid
- [ ] re-run the absolute models with more epochs, two seeds hit the cap
- [ ] one sealed run on both test sets

**Nice to have**
- [ ] feature-channel probe (descriptors, fingerprints)
- [ ] capacity-matched absolute control
- [ ] Merz external set, 41 records
- [ ] `environment.yml` with pinned versions

**Writing**
- [ ] `notebooks/audit.ipynb`, `notebooks/results.ipynb`
