# Frozen-model evaluation

Run from the project root after installing the [base dependencies](../README.md). Install PyTorch for your platform. GPU runs use CUDA with bfloat16 autocasting.

```sh
python -m pip install torch==2.6.0
python evaluate.py ett0 inputs/ETTh1.csv --limit 1
```

## Inputs

The loader checks file hashes against `benchmark/inputs.json`. The four CSDI checkpoints are in `benchmark/`.

| Dataset | File or directory |
|---|---|
| [French12](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Daily value-weighted 12 Industry Portfolios ZIP, saved as `inputs/french.zip` without recompression. |
| [ETTh1](https://github.com/zhouhaoyi/ETDataset/blob/main/ETT-small/ETTh1.csv) | Download the raw CSV to `inputs/ETTh1.csv`. |
| [AQI36](https://github.com/LMZZML/PriSTI) | Place PriSTI in `inputs/PriSTI/` with its configuration, data and `save/aqi36/model.pth`. |

The extended score files also cover [PhysioNet 2012 Set A](https://physionet.org/content/challenge-2012/1.0.0/) and [METR-LA](https://github.com/liyaguang/DCRNN).

## Sampling

Use one process per device. The sampler temporarily overrides PyTorch noise generation during replay.

```sh
python evaluate.py fr0 inputs/french.zip
python evaluate.py fr1 inputs/french.zip
python evaluate.py ett0 inputs/ETTh1.csv
python evaluate.py ett1 inputs/ETTh1.csv
python -m pip install pyyaml==6.0.2 scikit-learn==1.5.2
python evaluate.py aq inputs/PriSTI/data/pm25/SampleData/pm25_ground.txt --pristi inputs/PriSTI
python resampled_summary.py
```

The summary reads the five full runs in `results/resampled_50/` and skips previews created with `--limit`. For the missing-rate analysis, repeat each CSDI command with `--rate-subset --rate 30`, then with rates 50 and 70. Run `python resampled_summary.py` again to aggregate the twelve subsets.

## Attribution

The inference code in `csdi.py` and `diff_models.py` adapts [CSDI](https://github.com/ermongroup/CSDI) under the [MIT license](CSDI-LICENSE).
