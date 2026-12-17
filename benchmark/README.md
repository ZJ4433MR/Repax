# Optional frozen-model sampling

Run commands from the repository root. Use the environment from the main README. Install PyTorch separately for your platform. The CPU check used torch 2.6.0. The original sampler used CUDA and bfloat16 autocasting. For a GPU run install a CUDA-enabled build compatible with your driver and a GPU supporting bfloat16.

```sh
python -m pip install torch==2.6.0
python evaluate.py ett0 inputs/ETTh1.csv --limit 1
```

Supply the exact source snapshots listed in `inputs.json`. The loader checks their SHA-256, the selected windows, the mask hashes and kernel bandwidths. A later revision of a public file may not match. The offline analysis does not depend on these downloads.

| Source | Input |
|---|---|
| [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Daily value-weighted 12 Industry Portfolios ZIP. Keep the original compressed bytes. The library updates historical files. |
| [ETDataset](https://github.com/zhouhaoyi/ETDataset/blob/main/ETT-small/ETTh1.csv) | Raw ETTh1.csv |
| [PriSTI](https://github.com/LMZZML/PriSTI) | Upstream checkout with AQI36 data, config and released save/aqi36/model.pth |
| [PhysioNet 2012 Set A](https://physionet.org/content/challenge-2012/1.0.0/) and [METR-LA](https://github.com/liyaguang/DCRNN) | Extended evaluation only. No raw clinical records are required. |

## Base experiments

Place the source files in an inputs directory or replace the paths below. The four supplied model state dictionaries correspond to the two French12 and two ETTh1 checkpoints. Each run loads only the named checkpoint. The optional AQI36 run requires a trusted upstream PriSTI checkout and its dependencies.

```sh
python evaluate.py fr0 inputs/french.zip
python evaluate.py fr1 inputs/french.zip
python evaluate.py ett0 inputs/ETTh1.csv
python evaluate.py ett1 inputs/ETTh1.csv
python -m pip install pyyaml==6.0.2 scikit-learn==1.5.2
python evaluate.py aq inputs/PriSTI/data/pm25/SampleData/pm25_ground.txt --pristi inputs/PriSTI
python resampled_summary.py
```

The first four runs cover 1,434 CSDI tasks. PriSTI adds 240. The summary reads all five files in `results/resampled_50/`. Preview files produced by --limit are excluded. For the rate study repeat each of the four CSDI runs with `--rate-subset --rate 30`, then 50 and 70. The summary detects all twelve files automatically. Each subset uses every tenth window.

The evaluation temporarily supplies the pre-generated noise stream during a draw. Run one process per device without concurrent threads calling PyTorch samplers. Calibration, evaluation and independent replay use separate RNG tags. The historical seed prefix in panel.py is part of the hash function. Device RNGs, batch shapes and numerical libraries can change the individual draws. CPU preview runs are functional checks. Use the archived scores to check the exact published estimates.

## Attribution

The inference subset of [CSDI](https://github.com/ermongroup/CSDI) in csdi.py and diff_models.py is adapted under the [MIT license](CSDI-LICENSE). PriSTI is loaded from the separately supplied upstream project. The inputs directory is ignored by Git.
