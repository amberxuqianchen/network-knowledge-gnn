"""Cross-validated fit of Katz and the GNNs to the friendship judgments.

Katz is refitted per subject in every training fold, with omega_s fixed (netknow.katz.cv_fits). The
GNN predictions come from 04_train_gnn.py, averaged over seeds. All models share the same folds.

Outputs: results/tables/model_fit.csv            held-out log-likelihood per judgment and AUC
         results/tables/model_comparisons.csv    paired differences over subjects (95% CI, sign-flip p)
         results/tables/single_networks.csv      each seed's network alone, compared with Katz
         results/tables/hits_false_alarms.csv    'yes' rate for tied and untied pairs by distance
         results/tables/advantage_by_distance.csv  where the GNN's advantage over Katz comes from
         data/processed/oof_predictions.csv.gz   out-of-fold log-odds of every judgment
         data/processed/neural_predictions.csv.gz  out-of-fold log-odds of every fMRI face pair
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path
from scipy.special import expit

from netknow import data, katz, stats

GDIR = data.PROC / "gnn"
GNNS = ["gnn_visibility", "gnn_perceived", "gnn_distance", "no_mp_visibility"]
COMPARISONS = [(m, "katz") for m in GNNS] + [("gnn_visibility", "no_mp_visibility"),
                                             ("gnn_perceived", "gnn_visibility"),
                                             ("gnn_distance", "gnn_visibility")]

df = pd.read_csv(data.PROC / "friendship.csv.gz")
y = df.y.values.astype(float)
subs = df["sub"].values
inp = np.load(GDIR / "inputs_visibility.npz", allow_pickle=True)
folds = inp["folds"]
n_folds = int(folds.max()) + 1
nkeys = pd.DataFrame(dict(sub=inp["n_sub"], i=inp["n_i"], j=inp["n_j"], fold=inp["n_fold"]))

# ------------------------------------------------------------------ Katz
kz = np.load(data.PROC / "katz_fixed_omega.npz")
assert (kz["neural_keys"] == nkeys[["sub", "i", "j"]].to_numpy()).all()
eta = {}
eta["katz"], fits = katz.cv_fits(df, kz["trials"].astype(float), folds)
G_neural = kz["neural"].astype(float)
n_eta = {"katz": np.zeros(len(nkeys))}
for (s, k), f in fits.items():
    r = np.flatnonzero((nkeys["sub"].values == s) & (nkeys["fold"].values == k))
    n_eta["katz"][r] = katz.predict_grid(G_neural[:, None, r], f)

# ------------------------------------------------------------------ GNNs
eta_seed = {}
for m in GNNS:
    e, e_seed, ne = np.full(len(df), np.nan), None, np.full(len(nkeys), np.nan)
    for k in range(n_folds):
        p = np.load(GDIR / f"pred_{m}_f{k}.npz")
        te = folds == k
        if e_seed is None:
            e_seed = np.full((p["pred_seeds"].shape[0], len(df)), np.nan)
        e[te] = p["pred"]
        e_seed[:, te] = p["pred_seeds"]
        ne[p["n_rows"]] = p["n_logit"]
    assert np.isfinite(e).all() and np.isfinite(ne).all(), m
    eta[m], eta_seed[m], n_eta[m] = e, e_seed, ne

# ------------------------------------------------------------------ fit and comparisons
ll = {m: stats.bernoulli_ll(e, y) for m, e in eta.items()}
fit = pd.DataFrame([dict(model=m, ll_per_trial=(sm := stats.summarize(e, y, subs))["ll_per_trial"],
                         auc=sm["auc"], ll_sub_se=sm["ll_sub_se"]) for m, e in eta.items()])
comp = pd.DataFrame([dict(model=a, vs=b, **stats.paired_sub_diff(ll[a], ll[b], subs)) for a, b in COMPARISONS])
single = pd.DataFrame([dict(model=m, seed=a, ll_per_trial=(ll_s := stats.bernoulli_ll(e_s, y)).mean(),
                            **{f"vs_katz_{k}": v for k, v in
                               stats.paired_sub_diff(ll_s, ll["katz"], subs, n_boot=2000).items()})
                       for m in GNNS for a, e_s in enumerate(eta_seed[m])])
fit.to_csv(data.TABLES / "model_fit.csv", index=False)
comp.to_csv(data.TABLES / "model_comparisons.csv", index=False)
single.to_csv(data.TABLES / "single_networks.csv", index=False)

# ------------------------------------------------------------------ hits and false alarms by distance
# distance from the subject to the nearer member of the pair, along outgoing nominations (3 = 3 or more)
D = shortest_path(data.nominations() > 0, unweighted=True, directed=True)
T = data.tie_graph()
dist = np.minimum(np.minimum(D[subs, df.i.values], D[subs, df.j.values]), 3).astype(int)
tie = T[df.i.values, df.j.values].astype(int)
rates = []
for source in ["subjects", "katz", "gnn_visibility", "no_mp_visibility"]:
    p = y if source == "subjects" else expit(eta[source])
    for t in (1, 0):
        for dd in (1, 2, 3):
            m = (tie == t) & (dist == dd)
            rates.append(dict(source=source, tie=t, distance=dd, n=int(m.sum()), rate=p[m].mean()))
rates = pd.DataFrame(rates)
rates.to_csv(data.TABLES / "hits_false_alarms.csv", index=False)

# where the GNN's advantage over Katz comes from: each cell's contribution to the difference in
# log-likelihood per judgment (cell sum / all judgments, so the cells add up to the overall difference);
# untied pairs one step from the subject are also split by the distance of the farther member
far = np.minimum(np.maximum(D[subs, df.i.values], D[subs, df.j.values]), 3).astype(int)
prob = {m: np.clip(expit(eta[m]), 1e-12, 1 - 1e-12) for m in ["katz", "gnn_visibility", "no_mp_visibility"]}
ll_j = {m: y * np.log(p) + (1 - y) * np.log(1 - p) for m, p in prob.items()}
total = (ll_j["gnn_visibility"] - ll_j["katz"]).sum() / len(y)
cells = [(t, dd, None) for t in (1, 0) for dd in (1, 2, 3)] + [(0, 1, f) for f in (1, 2, 3)]
adv = []
for t, dd, f in cells:
    m = (tie == t) & (dist == dd) & (True if f is None else far == f)
    gain = (ll_j["gnn_visibility"][m] - ll_j["katz"][m]).sum() / len(y)
    adv.append(dict(tie=t, near=dd, far="all" if f is None else f, n=int(m.sum()), share=m.mean(),
                    gnn_minus_katz=gain, share_of_advantage=gain / total, subjects=y[m].mean(),
                    **{k: p[m].mean() for k, p in prob.items()}))
pd.DataFrame(adv).to_csv(data.TABLES / "advantage_by_distance.csv", index=False)

pd.DataFrame({"sub": subs, "i": df.i.values, "j": df.j.values, "y": y, "fold": folds, **eta}) \
    .to_csv(data.PROC / "oof_predictions.csv.gz", index=False)
nkeys.drop(columns="fold").assign(**n_eta).to_csv(data.PROC / "neural_predictions.csv.gz", index=False)

pd.set_option("display.width", 200)
print(fit.round(4).to_string(index=False), "\n")
print(comp.round(4).to_string(index=False), "\n")
print(single.groupby("model").agg(mean_ll=("ll_per_trial", "mean"), min_vs_katz=("vs_katz_diff", "min"),
                                  max_vs_katz=("vs_katz_diff", "max"), mean_vs_katz=("vs_katz_diff", "mean"),
                                  n_p05=("vs_katz_p", lambda p: int((p < .05).sum()))).round(4).to_string(), "\n")
print(rates.pivot_table(index=["tie", "distance"], columns="source", values="rate").round(3).to_string())
