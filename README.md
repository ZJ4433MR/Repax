# Repax

Time series imputation with diffusion noise replay.

## Quick start

Run these commands from the project root with Python 3.12.

```sh
python -m venv .venv
# Linux and macOS
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python check.py
python reproduce.py
```

## Commands

| Command | Inputs and outputs |
|---|---|
| `python check.py` | Tests the correction maps, ablations and controls. |
| `python reproduce.py --tables-only` | Computes tables and bootstrap intervals from the task scores and timing records in `scores/`. |
| `python simulation.py` | Runs five simulations with 256 replicates each, starting from seed 20261209. |
| `python reproduce.py` | Runs both the table calculations and simulations. |
| `python plots/build_figures.py` | Regenerates six figures in `plots/output/`. Figure 2 requires pdfLaTeX and TikZ. |

The analysis writes CSV files to `results/`. The extended comparison uses task scores for 15 sampler–dataset pairs. For fresh sampling on French12, ETTh1 and AQI36, see the [benchmark instructions](benchmark/README.md).

## Python API

```python
from repax import Repax

fit = Repax(Qanti, Zanti, Btime, Ctime)
bc = fit.correct("BC", first_B, raw_C)
cb = fit.correct("CB", first_C, raw_B)
```

- `Qanti` contains 32 joint draws in B,C order. Group the noise streams in quartets U,V,−U,−V.
- `Zanti` contains refreshed C followed by refreshed B. For row i, reveal the first block from row i XOR 1 and replay row i's noise.
- `Btime` and `Ctime` contain one integer time label per coordinate.
- Supply the first block as a vector or a matrix and the second as a matrix. Both calls return columns in B,C order.

## Output conventions

In the base tables, `path` measures sequential-to-direct discrepancy and `cross` measures between-order discrepancy. Both are scaled by 1,000,000. In `paired_intervals.csv`, score changes are fractions. In `extended.csv`, changes are percentages relative to B0.

Dataset keys are `fr` (French12), `ett` (ETTh1), `aq` (AQI36), `icu` (PhysioNet 2012 Set A) and `metr` (METR-LA).
