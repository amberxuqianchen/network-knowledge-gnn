"""Fit the Katz model to every subject's judgments and fix each subject's social horizon omega_s.

Each subject is fitted to all of their judgments by profile likelihood over a grid of gamma and omega
(netknow.katz). omega_s is then held fixed by every model: by Katz in cross-validation, where gamma
and the logistic weights are refitted in each fold, and by the GNN, whose observed network and
visibility features use it. The estimates are compared with Teoh et al.'s hierarchical Bayesian ones.

Outputs: data/processed/katz_params.csv          per-subject omega, gamma, b0, b1
         data/processed/katz_fixed_omega.npz      Katz value of every trial and fMRI face pair at the
                                                  subject's omega, for every gamma on the grid
         results/tables/katz_agreement.csv        Spearman correlation with Teoh et al.'s estimates
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from netknow import data, katz

t0 = time.time()
L = data.observed_layers()
df = pd.read_csv(data.PROC / "friendship.csv.gz")
nn = pd.read_csv(data.PROC / "neural.csv.gz")[["sub", "i", "j"]]
y = df.y.values.astype(float)

params = []
G_trials = np.zeros((len(katz.GAMMAS), len(df)), np.float32)
G_neural = np.zeros((len(katz.GAMMAS), len(nn)), np.float32)
for s in np.unique(df["sub"]):
    r = np.flatnonzero(df["sub"].values == s)
    q = np.flatnonzero(nn["sub"].values == s)
    Gt, Gn = katz.grid_values(L[s], [(df.i.values[r], df.j.values[r]), (nn.i.values[q], nn.j.values[q])])
    f = katz.fit_grid(Gt, y[r])
    params.append(dict(sub=s, omega=katz.OMEGAS[f["oi"]], gamma=katz.GAMMAS[f["ga"]],
                       b0=f["beta"][0], b1=f["beta"][1] / f["sd"], ll=f["ll_train"]))
    G_trials[:, r] = Gt[:, f["oi"]]
    G_neural[:, q] = Gn[:, f["oi"]]
params = pd.DataFrame(params)
params.to_csv(data.PROC / "katz_params.csv", index=False)
np.savez(data.PROC / "katz_fixed_omega.npz", trials=G_trials, neural=G_neural,
         neural_keys=nn[["sub", "i", "j"]].to_numpy())
print(f"fitted {len(params)} subjects in {time.time() - t0:.0f}s")

teoh = data.teoh_katz_params().set_index("sub")
j = params.set_index("sub").join(teoh[["blayer", "gamma"]].add_suffix("_teoh"), how="inner")
agree = pd.DataFrame([dict(parameter=p, n=len(j), spearman=spearmanr(j[p], j[f"{t}_teoh"])[0],
                           median=j[p].median(), median_teoh=j[f"{t}_teoh"].median())
                      for p, t in [("omega", "blayer"), ("gamma", "gamma")]])
agree.to_csv(data.TABLES / "katz_agreement.csv", index=False)
print(agree.round(3).to_string(index=False))
