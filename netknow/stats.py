"""Cross-validation folds, fit measures and the resampling tests used throughout."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def pair_folds(df: pd.DataFrame, k: int = 10, seed: int = 0) -> np.ndarray:
    """Fold of every trial, grouped by the unordered pair across all subjects: every judgment of
    (i, j) or (j, i), by any subject, falls in the same fold."""
    rng = np.random.default_rng(seed)
    lo = np.minimum(df.i.values, df.j.values)
    hi = np.maximum(df.i.values, df.j.values)
    codes, uniq = pd.factorize(pd.Series(list(zip(lo, hi))))
    fold_of = rng.permutation(len(uniq)) % k
    return fold_of[codes]


def bernoulli_ll(eta: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Log-likelihood of every trial given the predicted log-odds."""
    return y * eta - np.logaddexp(0, eta)


def summarize(eta: np.ndarray, y: np.ndarray, sub: np.ndarray) -> dict:
    ll = bernoulli_ll(eta, y)
    per_sub = pd.Series(ll).groupby(sub).mean()
    return dict(ll_per_trial=ll.mean(), auc=roc_auc_score(y, eta),
                ll_sub_se=per_sub.std(ddof=1) / np.sqrt(len(per_sub)))


def paired_sub_diff(ll_a: np.ndarray, ll_b: np.ndarray, sub: np.ndarray,
                    n_boot: int = 5000, seed: int = 0) -> dict:
    """Mean over subjects of the difference in log-likelihood per trial (a - b), with a bootstrap 95% CI
    over subjects and a two-sided sign-flip p value."""
    d = pd.Series(ll_a - ll_b).groupby(sub).mean().values
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, (n_boot, len(d))).mean(1)
    flips = (rng.choice([-1, 1], (n_boot, len(d))) * d).mean(1)
    return dict(diff=d.mean(), lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5),
                p=(np.sum(np.abs(flips) >= abs(d.mean())) + 1) / (n_boot + 1),
                n_better=int((d > 0).sum()), n_sub=len(d))


def mean_ci(x: np.ndarray, rng: np.random.Generator, n: int = 10000) -> dict:
    """Mean with a bootstrap 95% CI and a two-sided sign-flip p value."""
    boots = rng.choice(x, (n, len(x))).mean(1)
    flips = (rng.choice([-1, 1], (n, len(x))) * x).mean(1)
    return dict(mean=x.mean(), lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5),
                p=(np.sum(np.abs(flips) >= abs(x.mean())) + 1) / (n + 1))


def perm_spearman(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n: int = 10000):
    """Spearman correlation with a two-sided permutation p value. Returns (rho, p, n)."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = rankdata(x[ok]), rankdata(y[ok])
    r = np.corrcoef(x, y)[0, 1]
    null = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(n)])
    return r, (np.sum(np.abs(null) >= abs(r)) + 1) / (n + 1), int(ok.sum())


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg q values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out
