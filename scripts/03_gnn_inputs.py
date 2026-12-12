"""Build the GNN inputs for each kind of node feature, and the cross-validation design.

For subject s: the observed network A_s = omega_s ** layer, with omega_s from 02_fit_katz.py; the
distance d_s(v) from s to every person along outgoing nominations; and node features of one of three
kinds (netknow.gnn): visibility, perceived or distance.

Cross-validation: 10 folds grouped by the unordered pair across all subjects (stats.pair_folds), so
that no judgment of a test pair, by any subject, is used in training. Within each fold and seed, 10% of
the training pairs (again grouped by pair) are held out for early stopping. Every fMRI face pair is
assigned to the fold of its pair, so it is predicted by the model that never saw a judgment of it.

Outputs: data/processed/gnn/inputs_<feature>.npz
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from netknow import data, gnn, stats

GDIR = data.PROC / "gnn"
FEATURES = ("visibility", "perceived", "distance")
N_FOLDS = 10
SEEDS = tuple(range(int(os.environ.get("GNN_SEEDS", "10"))))


def pair_key(i, j):
    return pd.Series(list(zip(np.minimum(i, j), np.maximum(i, j))))


GDIR.mkdir(parents=True, exist_ok=True)
L = data.observed_layers()
W_out = (data.nominations() > 0).astype(float)
E_true, _ = gnn.spectral_embedding(data.tie_graph())
omega = pd.read_csv(data.PROC / "katz_params.csv").set_index("sub")["omega"]
df = pd.read_csv(data.PROC / "friendship.csv.gz")
nn = pd.read_csv(data.PROC / "neural.csv.gz")[["sub", "i", "j"]]

subjects = np.unique(df["sub"])
row = {s: k for k, s in enumerate(subjects)}
folds = stats.pair_folds(df, N_FOLDS, seed=1)
key = pair_key(df.i.values, df.j.values)
fold_of_pair = dict(zip(key, folds))
codes, uniq = pd.factorize(key)
val = np.zeros((N_FOLDS, len(SEEDS), len(df)), bool)
for k in range(N_FOLDS):
    for a, sd in enumerate(SEEDS):
        rng = np.random.default_rng(1000 * k + sd)
        v = rng.uniform(size=len(uniq)) < 0.1
        val[k, a] = v[codes] & (folds != k)
q = nn[nn["sub"].isin(row)].reset_index(drop=True)
n_fold = np.array([fold_of_pair[kk] for kk in pair_key(q.i.values, q.j.values)])

A_hat, Wt, feats = [], [], {f: [] for f in FEATURES}
for s in subjects:
    A = data.observed_adjacency(L[s], omega[s])
    d = gnn.ego_distance(W_out, s)
    ah, x_dist, w = gnn.subject_graph(A, d)
    A_hat.append(ah)
    Wt.append(w)
    feats["distance"].append(x_dist)
    feats["perceived"].append(gnn.perceived_embedding(A, E_true).astype(np.float32))
    feats["visibility"].append(gnn.visibility_embedding(E_true, d, omega[s]).astype(np.float32))

common = dict(A_hat=np.stack(A_hat), Wt=np.stack(Wt), sidx=df["sub"].map(row).values, i=df.i.values,
              j=df.j.values, y=df.y.values.astype(np.float32), folds=folds, val=val, seeds=np.array(SEEDS),
              subjects=subjects, n_sub=q["sub"].values, n_sidx=q["sub"].map(row).values, n_i=q.i.values,
              n_j=q.j.values, n_fold=n_fold)
for f in FEATURES:
    np.savez_compressed(GDIR / f"inputs_{f}.npz", X=np.stack(feats[f]), **common)
print(f"{len(subjects)} subjects, {len(df)} judgments, {len(q)} fMRI face pairs; {len(SEEDS)} seeds")
