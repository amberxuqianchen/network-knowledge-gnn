"""Do the models' pair representations predict neural pattern similarity in held-out subjects?

A model's representation of a face pair is its out-of-fold log-odds that the subject would judge the
pair to be friends (05_evaluate.py); no part of any model is fitted to neural data. All variables are
z-scored within subject, which removes each subject's bias and gain. For each held-out subject,
ordinary least squares on the other 42 subjects predicts the held-out subject's pattern similarity,
and the prediction is correlated with the observed values. The gain of a model is the increase in this
correlation when its representation is added to the two face visual similarity controls (SSIM, VGG).
Mean over the 43 subjects, 95% bootstrap CI (10,000 samples) and sign-flip p (10,000 flips).

Output: results/tables/neural_gain.csv (beta: coefficient of the model in the pooled regression)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from netknow import data, stats

MODELS = ["gnn_visibility", "no_mp_visibility", "katz"]
CONTROLS = ["ssim", "vgg"]
SKIP = {"erc_right": 7, "hpc_ant_right": 11}     # resampling runs that precede each region in the published analysis

nn = pd.read_csv(data.PROC / "neural.csv.gz")
pred = pd.read_csv(data.PROC / "neural_predictions.csv.gz")
d = nn.merge(data.visual_similarity(), on=["i", "j"], how="left").merge(pred, on=["sub", "i", "j"])
assert len(d) == len(nn)
sub = d["sub"].values
subs = np.unique(sub)
X = d[MODELS + CONTROLS + data.ROIS].astype(float)
g = X.groupby(sub)
Z = ((X - g.transform("mean")) / g.transform("std")).fillna(0.0)


def loso(roi, cols):
    """Correlation between predicted and observed similarity for each held-out subject."""
    y, M = Z[roi].to_numpy(), Z[cols].to_numpy()
    out = np.empty(len(subs))
    for k, s in enumerate(subs):
        te = sub == s
        b = np.linalg.lstsq(M[~te], y[~te], rcond=None)[0]
        out[k] = np.corrcoef(M[te] @ b, y[te])[0, 1]
    return out


rng = np.random.default_rng(0)
rows = []
for roi in data.ROIS:
    for _ in range(SKIP[roi]):                # advance the random stream to its state in the published analysis
        stats.mean_ci(np.zeros(len(subs)), rng)
    base = loso(roi, CONTROLS)
    for m in MODELS:
        beta = np.linalg.lstsq(Z[CONTROLS + [m]].to_numpy(), Z[roi].to_numpy(), rcond=None)[0][-1]
        rows.append(dict(roi=roi, model=m, n=len(subs), beta=beta,
                         **stats.mean_ci(loso(roi, CONTROLS + [m]) - base, rng)))
out = pd.DataFrame(rows)
out.to_csv(data.TABLES / "neural_gain.csv", index=False)
print(out.round(4).to_string(index=False))
