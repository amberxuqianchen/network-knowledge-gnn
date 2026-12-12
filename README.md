# Graph Neural Networks Outperform Katz on Friendship Judgments, Not on Neural Patterns

Amber X. Chen, Department of Psychological & Brain Sciences, University of California, Santa Barbara

This repository contains the code, result tables and figures for the paper. People infer who is friends
with whom from a partial view of their social network. Teoh et al. (2026) modelled this inference with a
fixed rule, Katz communicability over each person's distance-weighted view of the network. Here a graph
neural network (GNN) learns the rule from the judgments of 100 first-year students about which pairs of
their peers are friends, and is compared with Katz on held-out judgments, on its subject-specific
parameters, and on fMRI pattern similarity in right entorhinal cortex and right anterior hippocampus.

## Models

| Model | Description |
|---|---|
| Katz | Katz communicability on each subject's observed network, `(I - gamma/lambda_max * A_s)^-1`, with `A_s = omega_s ** layer` (Teoh et al., 2026), fitted per subject by profile likelihood |
| GNN | One network shared by all subjects: node features, 3 residual message-passing layers over the subject's observed network, and a symmetric pair read-out; each subject has a bias `a_s` and a GNN alignment `c_s`, how strongly their judgments follow the score (`netknow/gnn.py`) |
| GNN without message passing | The same model with 0 message-passing layers |

The GNN was trained with three kinds of node features: `visibility` (spectral coordinates in the true
network scaled by `omega_s ** distance`; the main model), `perceived` (spectral coordinates of the
subject's observed network, aligned to the true network) and `distance` (one-hot distance from the
subject). The social horizon `omega_s` comes from each subject's Katz fit and is used by every model.

All models are evaluated by 10-fold cross-validation in which every judgment of a pair, by any subject,
falls in the same fold. The GNNs are trained with 10 seeds and their predicted log-odds averaged.

## Repository layout

```
netknow/              Python package
  data.py             paths and loaders for the raw data (all ids converted to 0-indexed integers)
  katz.py             Katz model and its grid fit
  gnn.py              node features, the GNN, training
  stats.py            cross-validation folds, fit measures, bootstrap and permutation tests
scripts/              the analysis pipeline, run in numerical order (see below)
  slurm/              Slurm job scripts for the two GPU steps
tests/                unit tests (pytest)
results/tables/       result tables (CSV)
results/figures/      Figures 1-4 of the paper (600-dpi PNG)
data/                 raw data (not included) and the outputs of the trained networks (see data/README.md)
```

## Setup

```bash
conda env create -f environment.yml
conda activate network-knowledge-gnn
python -m pytest tests
```

Then download the data as described in [data/README.md](data/README.md).

## Running the analyses

Run every script from the repository root.

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `01_prepare_data.py` | reads and checks the raw data | `dataset_summary.csv` |
| 2 | `02_fit_katz.py` | fits Katz to every subject, fixing `omega_s` | `katz_agreement.csv` |
| 3 | `03_gnn_inputs.py` | builds the GNN inputs and the cross-validation folds | `data/processed/gnn/inputs_*.npz` |
| 4 | `04_train_gnn.py <model> <fold>` | trains one model on one fold (10 seeds) | `data/processed/gnn/pred_*.npz` |
| 5 | `05_evaluate.py` | cross-validates Katz; compares all models | `model_fit.csv`, `model_comparisons.csv`, `single_networks.csv`, `hits_false_alarms.csv`, `advantage_by_distance.csv` |
| 6 | `06_fit_subject_params.py <mode> <seed>` | fits the GNN to all judgments or to half of each subject's pairs | `data/processed/subject_params/*.npz` |
| 7 | `07_subject_params.py` | reliability of the subject parameters, and their relation to centrality and d' | `params_reliability.csv`, `params_centrality.csv`, `dprime_correlations.csv`, `subject_params.csv` |
| 8 | `08_neural.py` | held-out prediction of neural pattern similarity | `neural_gain.csv` |
| 9 | `09_figures.py` | Figures 1-4 | `results/figures/fig*.png` |

Steps 4 and 6 train neural networks: 4 models x 10 folds x 10 seeds in step 4, and 20 fits in step 6.
On one GPU a fold takes up to about 8 minutes (10 seeds) and a fit in step 6 about 30 seconds; on a CPU
they take much longer. On a Slurm cluster:

```bash
python scripts/01_prepare_data.py
python scripts/02_fit_katz.py
python scripts/03_gnn_inputs.py
mkdir -p logs
sbatch scripts/slurm/gnn_cv.sbatch
sbatch scripts/slurm/subject_params.sbatch
# when both jobs have finished:
python scripts/05_evaluate.py
python scripts/07_subject_params.py
python scripts/08_neural.py
python scripts/09_figures.py
```

The predictions of the trained networks (`data/processed/gnn/pred_*.npz`) and the subject-parameter fits
(`data/processed/subject_params/`) are included, so steps 4 and 6 can be skipped: after steps 1-3, steps 5
and 7-9 reproduce every table and figure. `TRAIN=0 bash scripts/run_all.sh` does this, and
`bash scripts/run_all.sh` runs the whole pipeline in sequence on one machine, retraining the networks. All other steps take
seconds to a few minutes on a laptop. Figure 4a needs the MNI template and atlases distributed with FSL
(see [data/README.md](data/README.md)).

## Where each result comes from

| Result in the paper | Table or figure |
|---|---|
| Dataset description (Section 2) | `dataset_summary.csv` |
| Agreement of the Katz fit with Teoh et al.'s estimates (Appendix A.1) | `katz_agreement.csv` |
| Choice of node features (Section 3.2) | `model_fit.csv`, `model_comparisons.csv` |
| Fit to held-out judgments, with and without message passing (Section 4.1, Figure 2a) | `model_fit.csv`, `model_comparisons.csv`, `single_networks.csv` |
| Hits and false alarms by distance (Section 4.1, Figure 2b-c) | `hits_false_alarms.csv` |
| Sources of the GNN's advantage over Katz (Section 4.1, Appendix table) | `advantage_by_distance.csv` |
| Subject parameters and network position (Section 4.2, Figure 3) | `params_reliability.csv`, `params_centrality.csv`, `dprime_correlations.csv`, `subject_params.csv` |
| Neural representational similarity, increase in held-out r (Section 4.3, Figure 4b) | `neural_gain.csv` |
| The GNN (Figure 1) | `fig1_model.png`; the count of shared weights is computed from `netknow/gnn.py` |

Model names in the tables: `katz`, `gnn_visibility` (the GNN), `gnn_perceived`, `gnn_distance`, and
`no_mp_visibility` (the GNN without message passing).

## Reproducibility

Cross-validation folds, early-stopping sets and network initialisations are seeded, so the inputs and
the Katz results are reproduced exactly. The networks behind the tables in `results/` were trained on an
NVIDIA A100 GPU, and their outputs are included in `data/processed/`. Floating-point arithmetic differs between devices, so retraining, especially on a CPU,
can stop at a different epoch and gives close but not identical predictions (for one fold retrained on a
CPU, r = .997 with the GPU predictions). Confidence intervals and p values from bootstrap, sign-flip and
permutation tests use seeded random numbers.

## References

Teoh, Y. Y., Son, J.-Y., Xia, A., Bhandari, A., & FeldmanHall, O. (2026). Medial temporal lobe encodes
cognitive maps of real-world social networks. *Proceedings of the National Academy of Sciences*, 123(16),
e2523345123. https://doi.org/10.1073/pnas.2523345123

Katz, L. (1953). A new status index derived from sociometric analysis. *Psychometrika*, 18, 39-43.

Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks.
*International Conference on Learning Representations*.

Poppenk, J., Evensmoen, H. R., Moscovitch, M., & Nadel, L. (2013). Long-axis specialization of the human
hippocampus. *Trends in Cognitive Sciences*, 17, 230-240.

## License

The code is released under the MIT License (see `LICENSE`). The data belong to Teoh et al. (2026) and
are subject to the terms of their release.
