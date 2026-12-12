"""Fit the GNN (visibility features) once and save every subject's bias a_s and log gain c_s.

Modes:
  full   all judgments (10% of pairs held out for early stopping)
  half0  each subject's judgments of half of their pairs (even-ranked pairs)
  half1  the other half (odd-ranked pairs); half0 and half1 give the split-half reliability
Both orders of a pair always stay in the same half.

Usage: python scripts/06_fit_subject_params.py <mode> <seed> [device]
Output: data/processed/subject_params/params_<mode>_s<seed>.npz
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from netknow import data, gnn

mode, seed = sys.argv[1], int(sys.argv[2])
device = sys.argv[3] if len(sys.argv) > 3 else ("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(1)
t0 = time.time()
z = np.load(data.PROC / "gnn" / "inputs_visibility.npz", allow_pickle=True)
tensors = {k: torch.as_tensor(z[k]) for k in ["A_hat", "X", "Wt", "sidx", "i", "j", "y"]}
sidx, i, j = z["sidx"], z["i"], z["j"]
lo, hi = np.minimum(i, j), np.maximum(i, j)

rows = np.arange(len(sidx))
if mode in ("half0", "half1"):
    keep = np.zeros(len(sidx), bool)
    for p in np.unique(sidx):
        r = np.flatnonzero(sidx == p)
        keys = lo[r] * 1000 + hi[r]
        rank = {k: n for n, k in enumerate(np.unique(keys))}
        half = np.array([rank[k] % 2 for k in keys])
        keep[r[half == (0 if mode == "half0" else 1)]] = True
    rows = np.flatnonzero(keep)

# early stopping on 10% of the pairs, grouped across subjects
rng = np.random.default_rng(5000 + seed)
pair_code = lo * 1000 + hi
uniq = np.unique(pair_code[rows])
val_pairs = set(uniq[rng.uniform(size=len(uniq)) < 0.1])
is_val = np.array([c in val_pairs for c in pair_code[rows]])

model, ep, cap = gnn.train(tensors, rows[~is_val], rows[is_val], seed=seed, layers=3, device=device)
with torch.no_grad():
    a0 = model.a0.item()
    da = model.da.weight[:, 0].cpu().numpy()
    dc = model.dc.weight[:, 0].cpu().numpy()
out = data.PROC / "subject_params"
out.mkdir(exist_ok=True)
np.savez(out / f"params_{mode}_s{seed}.npz", a=a0 + da, c=dc, subjects=z["subjects"], best_epoch=ep,
         hit_cap=cap, n_rows=len(rows))
print(f"{mode} seed {seed}: best epoch {ep}, {len(rows)} judgments ({time.time() - t0:.0f}s, {device})")
