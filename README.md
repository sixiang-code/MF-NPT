# MF-NPT

MF-NPT detects anomalous nodes in an unlabeled target graph by combining classifiers and normal-node prototypes learned from labeled source graphs with evidence from the target graph's attributes and neighborhoods.

[![MF-NPT framework showing source pre-training and frozen target inference](assets/framework.png)](assets/framework.pdf)

## Installation

From the repository root, install the dependencies in a Python 3.12 environment. The reference setup uses PyTorch 2.8.0 with CUDA 12.8 on Linux.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Main experiment

The command below trains on four source graphs and evaluates eight target graphs across five seeds. The datasets are included in `raw_data/`. Choose a fresh output directory for each run.

```bash
python main.py --raw-data-dir ./raw_data --results-dir results/main \
    --seeds 0,1,2,3,4 --epochs 200 --device cuda
```
