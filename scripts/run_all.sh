#!/bin/bash
# Full pipeline, run from the repository root: bash scripts/run_all.sh
# Steps 04 and 06 train 400 and 20 networks; on a CPU this takes many hours. On a Slurm cluster, submit
# scripts/slurm/gnn_cv.sbatch and scripts/slurm/subject_params.sbatch instead (see README.md).
# TRAIN=0 skips both steps and uses the included outputs in data/processed/.
set -euo pipefail
PYTHON=${PYTHON:-python}
TRAIN=${TRAIN:-1}

$PYTHON scripts/01_prepare_data.py
$PYTHON scripts/02_fit_katz.py
$PYTHON scripts/03_gnn_inputs.py

if [ "$TRAIN" = 1 ]; then
  for model in gnn_visibility gnn_perceived gnn_distance no_mp_visibility; do
    for fold in 0 1 2 3 4 5 6 7 8 9; do
      $PYTHON scripts/04_train_gnn.py "$model" "$fold"
    done
  done
fi
$PYTHON scripts/05_evaluate.py

if [ "$TRAIN" = 1 ]; then
  for seed in 0 1 2 3 4 5 6 7 8 9; do $PYTHON scripts/06_fit_subject_params.py full "$seed"; done
  for seed in 0 1 2 3 4; do
    $PYTHON scripts/06_fit_subject_params.py half0 "$seed"
    $PYTHON scripts/06_fit_subject_params.py half1 "$seed"
  done
fi
$PYTHON scripts/07_subject_params.py

$PYTHON scripts/08_neural.py
$PYTHON scripts/09_figures.py
