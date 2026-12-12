"""Read the raw data, convert all ids to 0-indexed integers, check them, and summarise the dataset.

Outputs: data/processed/{friendship,neural}.csv.gz, data/processed/layers.npy,
         results/tables/dataset_summary.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from netknow import data

data.PROC.mkdir(parents=True, exist_ok=True)
data.TABLES.mkdir(parents=True, exist_ok=True)
N = data.N_NODES

fr = data.friendship_trials()
nn = data.neural()
for name, df in [("friendship", fr), ("neural", nn)]:
    for c in ["sub", "i", "j"]:
        assert df[c].between(0, N - 1).all(), (name, c)
    df.to_csv(data.PROC / f"{name}.csv.gz", index=False)

L = data.observed_layers()
assert np.isfinite(np.diagonal(L, axis1=1, axis2=2)).all(), "missing layer-0 diagonal"
T = data.tie_graph()
assert ((np.isfinite(L) & ~np.eye(N, dtype=bool)) <= (T > 0)).all(), "an observed tie is not a true tie"

judged = fr.groupby("sub").apply(lambda d: len(set(zip(np.minimum(d.i, d.j), np.maximum(d.i, d.j)))),
                                 include_groups=False)
faces = nn.groupby("sub").apply(lambda d: len(set(d.i) | set(d.j)), include_groups=False)
summary = pd.DataFrame([
    ("people in the network", N),
    ("subjects with judgments", fr["sub"].nunique()),
    ("judgments per subject", fr.groupby("sub").size().median()),
    ("judged pairs per subject", judged.median()),
    ("subjects with fMRI", nn["sub"].nunique()),
    ("faces per fMRI subject", faces.median()),
    ("face pairs per fMRI subject", nn.groupby("sub").size().median()),
    ("share of judged pairs that are friends (mutual nomination)", data.mutual_graph()[fr.i, fr.j].mean()),
    ("share of judged pairs that are ties (nomination in either direction)", T[fr.i, fr.j].mean()),
    ("share of 'yes' judgments", fr.y.mean()),
], columns=["quantity", "value"])
summary.to_csv(data.TABLES / "dataset_summary.csv", index=False)
print(summary.to_string(index=False))
