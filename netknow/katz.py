"""Katz communicability model of friendship judgments (Teoh et al., 2026).

  A_s          = omega_s ** layer         (subject s's observed network; unobserved ties 0)
  K_s          = (I - gamma / lambda_max * A_s)^-1
  P(yes | i, j) = logistic(b0 + b1 * z((K_s[i, j] + K_s[j, i]) / 2))

Teoh et al. fit this model with hierarchical Bayesian MCMC. Here each subject is fitted by profile
likelihood: the Katz values are computed on a grid of (gamma, omega), a logistic regression is fitted
in every grid cell, and the cell with the highest likelihood is kept. Because the grid values are
precomputed, the fit is fast enough to repeat inside every cross-validation fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from . import data

GAMMAS = np.round(np.concatenate([np.linspace(0.05, 0.9, 18), [0.93, 0.95, 0.97, 0.98, 0.99]]), 3)
OMEGAS = np.round(np.linspace(0.05, 1.0, 20), 3)


def katz(A: np.ndarray, gamma: float) -> np.ndarray:
    lam = np.max(np.abs(np.linalg.eigvalsh(A)))
    n = A.shape[0]
    return np.linalg.solve(np.eye(n) - gamma / lam * A, np.eye(n))


def sym_value(V: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    return 0.5 * (V[i, j] + V[j, i])


def grid_values(L_s: np.ndarray, pairs: list, omegas=OMEGAS, gammas=GAMMAS) -> list:
    """Katz value of every pair on the (gamma, omega) grid. pairs: list of (i, j) index arrays.
    Returns one float32 array (n_gamma, n_omega, n_pairs) per entry of pairs."""
    out = [np.empty((len(gammas), len(omegas), len(i)), np.float32) for i, _ in pairs]
    for b, w in enumerate(omegas):
        A = data.observed_adjacency(L_s, w)
        for a, g in enumerate(gammas):
            K = katz(A, g)
            for o, (i, j) in zip(out, pairs):
                o[a, b] = sym_value(K, i, j)
    return out


def fit_grid(G: np.ndarray, y: np.ndarray, train: np.ndarray | None = None,
             n_iter: int = 100, ridge: float = 1e-2) -> dict:
    """Profile-likelihood fit over a precomputed grid G (n_gamma, n_omega, n_trials).

    Every cell gets its own logistic regression y ~ b0 + b1 * z(x), with x standardised on the training
    trials, solved for all cells at once by damped Newton steps. Returns the best cell."""
    if train is None:
        train = np.ones(len(y), bool)
    na, nb, _ = G.shape
    X = G[:, :, train].reshape(na * nb, -1).astype(float)
    yt = y[train]
    mu, sd = X.mean(1), X.std(1)
    valid = sd > 1e-12
    Z = (X - mu[:, None]) / np.where(valid, sd, 1)[:, None]
    b0 = np.full(Z.shape[0], np.log((yt.mean() + 1e-3) / (1 - yt.mean() + 1e-3)))
    b1 = np.zeros(Z.shape[0])
    for _ in range(n_iter):
        p = expit(b0[:, None] + b1[:, None] * Z)
        r = yt[None, :] - p
        w = p * (1 - p)
        g0 = r.sum(1) - ridge * b0
        g1 = (r * Z).sum(1) - ridge * b1
        h00 = w.sum(1) + ridge
        h01 = (w * Z).sum(1)
        h11 = (w * Z * Z).sum(1) + ridge
        det = h00 * h11 - h01 ** 2
        d0 = (h11 * g0 - h01 * g1) / det
        d1 = (h00 * g1 - h01 * g0) / det
        scale = np.minimum(1.0, 1.0 / np.maximum(np.abs(d0), np.abs(d1)))
        b0 += scale * d0
        b1 += scale * d1
        if max(np.abs(d0).max(), np.abs(d1).max()) < 1e-8:
            break
    eta = b0[:, None] + b1[:, None] * Z
    ll = (yt[None, :] * eta - np.logaddexp(0, eta)).sum(1)
    ll[~valid] = -np.inf
    if not valid.any():                       # constant predictor in the training data: intercept only
        p0 = np.clip(yt.mean(), 1e-4, 1 - 1e-4)
        return dict(ga=0, oi=0, beta=np.array([np.log(p0 / (1 - p0)), 0.0]), mu=0.0, sd=1.0,
                    ll_train=float(np.sum(yt * np.log(p0) + (1 - yt) * np.log(1 - p0))))
    c = int(np.argmax(ll))
    return dict(ga=c // nb, oi=c % nb, beta=np.array([b0[c], b1[c]]), mu=mu[c], sd=sd[c],
                ll_train=float(ll[c]))


def predict_grid(G: np.ndarray, fit: dict) -> np.ndarray:
    """Log-odds of 'yes' for every trial, from a fit_grid result."""
    x = (G[fit["ga"], fit["oi"]] - fit["mu"]) / fit["sd"]
    return fit["beta"][0] + fit["beta"][1] * x


def cv_fits(df: pd.DataFrame, G: np.ndarray, folds: np.ndarray):
    """Cross-validated fit of every subject with omega fixed, so that only gamma, b0 and b1 are refitted
    in each training fold. G: (n_gamma, n_trials) Katz values at each subject's omega.
    Returns (out-of-fold log-odds for every trial, {(sub, fold): fit})."""
    y = df.y.values.astype(float)
    subs = df["sub"].values
    eta = np.zeros(len(df))
    fits = {}
    for s in np.unique(subs):
        r = np.flatnonzero(subs == s)
        Gs = G[:, None, r]
        for k in np.unique(folds):
            tr = folds[r] != k
            f = fit_grid(Gs, y[r], tr)
            eta[r[~tr]] = predict_grid(Gs, f)[~tr]
            fits[(s, k)] = f
    return eta, fits
