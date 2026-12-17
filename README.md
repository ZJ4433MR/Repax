# Repax

**Aligning Joint Distributions across Time Series Imputation Paths via Diffusion Noise Replay**

This repository contains the correction algorithm, the frozen-model evaluation code for the base study, and the per-task scores used to compute the paper's tables. The default run requires no GPU, network connection after installation, or access to patient records.

## Reproduce the paper on CPU

Extract the ZIP first. In the directory containing this file, use Python 3.12 in a new virtual environment.

```sh
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell users instead run .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python check.py
python reproduce.py
```

The last command verifies the score files, computes the tables, and reruns all five bivariate simulations from seed 20261209 (256 replicates per setting). It writes CSVs to `results/` and stops on a failed numerical check. For the tables alone use `python reproduce.py --tables-only`. Run Python with assertions enabled.

| Analysis | Output under results/ | Check |
|---|---|---|
| Base CSDI, 239 windows | dataset_means.csv, csdi.csv, paired_intervals.csv | 45.80% and 48.48% reductions |
| Three mask types, AQI36 transfer | mask_means.csv, mask_changes.csv | Mask means by domain and order |
| Five ablations and independent noise | paired_intervals.csv | Repax minus independent replay is −58.92 and −100.45 in scaled discrepancy units |
| All 1,674 tasks | task_changes.csv | Both discrepancies decrease in 1,505 tasks, with 1,421 certified |
| Joint predictions and energy distance | joint_scores.csv, energy.csv | Energy distance reductions of 33.78% and 37.63% |
| Missing fractions | rate.csv | 30%, 50% and 70% masks |
| Known distributions | simulation.csv | 33.5% and 23.2% reductions with both shift and dependence bias |
| Extended comparison | cells.csv, extended.csv, seed_changes.csv | 79.36% order reduction on full draws, 79.14% on held-out draws |
| Additional windows | extended.csv, scope other_windows | 75.75% order reduction |
| Single-query time and memory | timings.csv | Medians and peaks from three recorded runs per method and checkpoint |

### Figures

Install pdfLaTeX with TikZ for Figure 2. Run `python plots/build_figures.py` to generate all six PDFs under `plots/output/`. This command recalculates the table inputs. Figures 1 and 3 also use the included ETTh1 window and quantiles. Figure 6 is a redraw from all 20 seed-level changes per model and dataset. Rendering may vary with fonts and TeX versions.

### What the numbers represent

The CPU run uses scores recorded after sampling for the real datasets. It does not train diffusion networks. The five known-law simulations execute the estimator on newly generated draws. The hardware table aggregates the recorded GPU timings.

- `path` is the sequential-to-direct squared kernel discrepancy, `cross` is the between-order discrepancy. Both are scaled by one million in the base files. A negative estimate is possible for the off-diagonal estimator.
- For the CSDI discrepancy reductions, average French12 and ETTh1 means first, then compute the ratio. For predictive scores, average the two within-dataset relative changes. The paired interval file gives absolute discrepancy differences and fractional score changes. Multiply the latter by 100 for percentages. Bootstrap resampling uses 10,000 replicates with date blocks.
- `NoSpectrum`, `NoWitness`, `NoInteraction`, `NoFeedback` and `CheckRaw` remove the spectral reference, kernel directions, cross-covariance term, conditional response and score proxy respectively. Independent replay uses every fifth window.
- The extended comparison uses 15 model–dataset pairs with 8 windows, 3 masks and 20 inference seeds each. Signed changes are computed from within-pair means, with equal weight across pairs. Negative changes favor the method. The full and held-out samples overlap. The 1,554 additional tasks use five checkpoint groups.
- Dataset keys fr, ett, aq, icu and metr denote French12, ETTh1, AQI36, PhysioNet Challenge 2012 Set A and METR-LA. The score files contain no raw ICU records. See [data sources and optional sampling](benchmark/README.md).

## Use the correction on a new query

```python
from repax import Repax, RobustRepax
fit = Repax(Qanti, Zanti, Btime, Ctime)
bc = fit.correct("BC", first_B, raw_C)
cb = fit.correct("CB", first_C, raw_B)
```

Both outputs are in B,C order. A first block can be one vector or a matrix with one row per draw. The second block must be a matrix. Each fit uses 32 direct rows and two sets of 32 replays. Group complete noise trajectories as U,V,−U,−V. For row i, use row i XOR 1 as the reveal and replay row i's own noise. Qanti columns are B,C. Zanti columns are refreshed C, refreshed B. Time vectors contain one integer time label per coordinate. Keep evaluation draws separate from calibration.

`repax/extended.py` evaluates fresh draws with one, two or four independent probe banks for the same task. `repax/controls.py` implements the four matched controls. `check.py` exercises the three variants, both orders, larger budgets, ablations and controls.

## Scope

Four fitted CSDI checkpoints are included. The AQI36 transfer evaluation uses the separately distributed PriSTI model. The extended study is reproducible from task scores. Its complete set of training checkpoints and trajectory banks is not distributed here, so regenerating all 15 pairs from raw data is outside the scope of this archive. No third-party datasets need to be downloaded for the default run.
