#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python verify_dataset.py
python -u train.py --seed 242 --epochs 200 --batch-size 64 --workers 4 --threads 4 --output-dir outputs_seed242 "$@"
python evaluate_self_experiment.py --checkpoint outputs_seed242/best.pt
