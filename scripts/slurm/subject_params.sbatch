#!/bin/bash
# Subject parameters (06_fit_subject_params.py) on a Slurm GPU node: task 0 fits all judgments (10 seeds),
# tasks 1 and 2 fit the two halves of every subject's pairs (5 seeds each); 4 fits at a time per GPU.
# Run scripts/03_gnn_inputs.py first, then from the repository root:
#   mkdir -p logs && sbatch scripts/slurm/subject_params.sbatch
#SBATCH --job-name=subject_params
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PYTHON=${PYTHON:-python}
case $SLURM_ARRAY_TASK_ID in
  0) MODE=full;  SEEDS="0 1 2 3 4 5 6 7 8 9" ;;
  1) MODE=half0; SEEDS="0 1 2 3 4" ;;
  2) MODE=half1; SEEDS="0 1 2 3 4" ;;
esac
printf "%s\n" $SEEDS | xargs -P 4 -I{} "$PYTHON" -u scripts/06_fit_subject_params.py "$MODE" {} cuda
