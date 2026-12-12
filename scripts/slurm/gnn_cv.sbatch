#!/bin/bash
# Cross-validated GNN training (04_train_gnn.py) on a Slurm GPU node: one array task per model, and
# within a task the 10 folds run 4 at a time on one GPU (the models are small).
# Run scripts/03_gnn_inputs.py first, then from the repository root:
#   mkdir -p logs && sbatch scripts/slurm/gnn_cv.sbatch
# Adjust the partition and GPU request to your cluster.
#SBATCH --job-name=gnn_cv
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PYTHON=${PYTHON:-python}
MODELS=(gnn_visibility gnn_perceived gnn_distance no_mp_visibility)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
seq 0 9 | xargs -P 4 -I{} "$PYTHON" -u scripts/04_train_gnn.py "$MODEL" {} cuda
