# Gas adsorption isotherm prediction

## Overview

A Transformer guided by classical adsorption models predicts gas adsorption isotherms from porous material descriptors, gas properties, temperature, and pressure. This repository provides the trained model, data, and code for prediction, training, and evaluation.

## Installation

Use Python 3.10 or newer. From the repository root, install NumPy, pandas, PyTorch, SciPy, scikit-learn, and Matplotlib:

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the prediction demo:

```bash
python demo.py
```

The demo predicts H2 adsorption in JUC-551 at 298 K and saves the result to `outputs/isotherm.csv`.

Retrain the model:

```bash
python reproducibility/train.py --seed 242 --epochs 200 --batch-size 64 --workers 4 --threads 4 --output-dir outputs_seed242
```

Training results are saved to `reproducibility/outputs_seed242/`. A GPU is used automatically when available.

Evaluate the released model on the test set:

```bash
python reproducibility/evaluate_checkpoint.py
```

Predictions and metrics are saved to `reproducibility/outputs/evaluation/`.
