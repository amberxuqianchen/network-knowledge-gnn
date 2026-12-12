"""Train one model on the training pairs of one cross-validation fold, once per seed, and predict the
held-out judgments and the fMRI face pairs of that fold.

Models:
  gnn_visibility    visibility features, 3 message-passing layers (the main model)
  gnn_perceived     perceived features, 3 layers
  gnn_distance      one-hot distance features, 3 layers
  no_mp_visibility  visibility features, no message passing

Usage: python scripts/04_train_gnn.py <model> <fold> [device]
Output: data/processed/gnn/pred_<model>_f<fold>.npz (log-odds averaged over seeds, and per seed)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from netknow import data, gnn

MODELS = {"gnn_visibility": ("visibility", 3), "gnn_perceived": ("perceived", 3),
          "gnn_distance": ("distance", 3), "no_mp_visibility": ("visibility", 0)}

name, fold = sys.argv[1], int(sys.argv[2])
device = sys.argv[3] if len(sys.argv) > 3 else ("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(1)
feature, layers = MODELS[name]
GDIR = data.PROC / "gnn"
t0 = time.time()
z = np.load(GDIR / f"inputs_{feature}.npz", allow_pickle=True)
tensors = {k: torch.as_tensor(z[k]) for k in ["A_hat", "X", "Wt", "sidx", "i", "j", "y"]}
folds = z["folds"]
test = np.flatnonzero(folds == fold)
n_rows = np.flatnonzero(z["n_fold"] == fold)

preds, n_logits, epochs, caps = [], [], [], []
for a, seed in enumerate(z["seeds"]):
    val = z["val"][fold, a]
    fit_rows = np.flatnonzero((folds != fold) & ~val)
    model, ep, cap = gnn.train(tensors, fit_rows, np.flatnonzero(val), seed=int(seed), layers=layers,
                               device=device)
    preds.append(gnn.predict(model, tensors, z["sidx"][test], z["i"][test], z["j"][test]))
    n_logits.append(gnn.predict(model, tensors, z["n_sidx"][n_rows], z["n_i"][n_rows], z["n_j"][n_rows]))
    epochs.append(ep)
    caps.append(cap)
    print(f"{name} fold {fold} seed {seed}: best epoch {ep}{' (epoch cap)' if cap else ''} "
          f"({time.time() - t0:.0f}s)", flush=True)
np.savez(GDIR / f"pred_{name}_f{fold}.npz", pred=np.mean(preds, 0), pred_seeds=np.stack(preds),
         n_rows=n_rows, n_logit=np.mean(n_logits, 0), epochs=np.array(epochs), hit_cap=np.array(caps))
