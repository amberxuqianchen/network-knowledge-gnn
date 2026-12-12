"""Subject parameters of the GNN: reliability and relation to network position and to sensitivity.

Parameters per subject:
  gain     c_s, the log gain: how steeply the subject's judgments follow the shared score
  bias     a_s: the subject's baseline tendency to answer 'friends'
  horizon  omega_s from the Katz fit (02_fit_katz.py)
The scale of the score is arbitrary in each trained network, so gain and bias are z-scored across
subjects within each seed (10 full-data fits) and then averaged. Split-half reliability correlates the
estimates from the two halves of every subject's pairs (5 seeds each), with the Spearman-Brown
correction.

Network position (wave-2 nominations): in-degree, out-degree and PageRank percentile in the directed
network; betweenness and closeness in the undirected network. Each parameter is correlated with each
measure (Spearman; permutation p, 10,000 shuffles; Benjamini-Hochberg q over the 15 tests).
Sensitivity: each subject's d' for telling true ties from non-ties.

Outputs: results/tables/subject_params.csv, params_reliability.csv, params_centrality.csv,
         dprime_correlations.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr

from netknow import data, stats

PDIR = data.PROC / "subject_params"
PARAMS = ["gain", "bias", "horizon"]
POSITION = ["in_degree", "out_degree", "pagerank_pct", "betweenness", "closeness"]


def zs(x):
    return (x - x.mean()) / x.std()


def load(mode, seeds):
    G, B, subjects = [], [], None
    for s in seeds:
        z = np.load(PDIR / f"params_{mode}_s{s}.npz", allow_pickle=True)
        subjects = z["subjects"]
        G.append(zs(z["c"]))
        B.append(zs(z["a"]))
    return np.array(G), np.array(B), subjects


def seed_consistency(M):
    return float(np.mean([spearmanr(M[a], M[b])[0] for a in range(len(M)) for b in range(a + 1, len(M))]))


# ------------------------------------------------------------------ parameters and reliability
Gf, Bf, subjects = load("full", range(10))
G0, B0, _ = load("half0", range(5))
G1, B1, _ = load("half1", range(5))
omega = pd.read_csv(data.PROC / "katz_params.csv").set_index("sub")["omega"]
subj = pd.DataFrame({"sub": subjects, "gain": Gf.mean(0), "bias": Bf.mean(0), "horizon": omega.loc[subjects].values})
rel = []
for name, F, H0, H1 in [("gain", Gf, G0, G1), ("bias", Bf, B0, B1)]:
    r = spearmanr(H0.mean(0), H1.mean(0))[0]
    rel.append(dict(parameter=name, seed_consistency=seed_consistency(F), split_half_r=r,
                    spearman_brown=2 * r / (1 + r)))
rel = pd.DataFrame(rel)
rel.to_csv(data.TABLES / "params_reliability.csv", index=False)

# ------------------------------------------------------------------ sensitivity (d')
df = pd.read_csv(data.PROC / "friendship.csv.gz")
df["tie"] = data.tie_graph()[df.i, df.j]


def dprime(g):
    hit = (g.y[g.tie == 1].sum() + .5) / ((g.tie == 1).sum() + 1)
    fa = (g.y[g.tie == 0].sum() + .5) / ((g.tie == 0).sum() + 1)
    return norm.ppf(hit) - norm.ppf(fa)


subj["dprime"] = df.groupby("sub").apply(dprime, include_groups=False).loc[subjects].values

# ------------------------------------------------------------------ network position
W = data.nominations() > 0
Gd = nx.DiGraph([(a, b) for a, b in zip(*np.nonzero(W))])
Gd.add_nodes_from(range(data.N_NODES))
Gu = Gd.to_undirected()
pr = nx.pagerank(Gd, alpha=0.85)
pr = np.array([pr[v] for v in range(data.N_NODES)])
pos = pd.DataFrame({"sub": np.arange(data.N_NODES), "in_degree": W.sum(0), "out_degree": W.sum(1),
                    "pagerank_pct": (rankdata(pr) - 1) / (len(pr) - 1)})
pos["betweenness"] = pos["sub"].map(nx.betweenness_centrality(Gu))
pos["closeness"] = pos["sub"].map(nx.closeness_centrality(Gu))
subj = subj.merge(pos, on="sub")
subj.to_csv(data.TABLES / "subject_params.csv", index=False)

rng = np.random.default_rng(0)
for _ in range(12 * 10000):              # advance the random stream to its state in the published analysis
    rng.permutation(43)
cent = []
for p in PARAMS:
    for v in POSITION:
        r, pv, n = stats.perm_spearman(subj[p].values, subj[v].values, rng)
        cent.append(dict(parameter=p, position=v, n=n, spearman_r=r, p=pv))
cent = pd.DataFrame(cent)
cent["q"] = stats.bh(cent.p)
cent.to_csv(data.TABLES / "params_centrality.csv", index=False)

dp = pd.DataFrame([dict(x="dprime", y=v, n=len(subj), spearman_r=(t := spearmanr(subj.dprime, subj[v]))[0],
                        p=t[1]) for v in ["gain"] + POSITION])
dp.to_csv(data.TABLES / "dprime_correlations.csv", index=False)

pd.set_option("display.width", 200)
print(rel.round(3).to_string(index=False), "\n")
print(cent.round(3).to_string(index=False), "\n")
print(dp.round(3).to_string(index=False))
