"""Paths and loaders for the Teoh et al. (2026) dormitory data.

All tables returned here use 0-indexed person ids (the row order of pps_names.csv). The raw files
mix names, 1-indexed ids and 0-indexed ids; every conversion happens in this module.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "teoh"
DATA = RAW / "Data"
PROC = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

N_NODES = 187
ROIS = ["erc_right", "hpc_ant_right"]          # right entorhinal cortex, right anterior hippocampus


@lru_cache(None)
def names() -> pd.Series:
    """0-indexed id -> (pseudonymous) name."""
    df = pd.read_csv(DATA / "pps_names.csv")
    assert len(df) == N_NODES and (df.sub_id.values == np.arange(1, N_NODES + 1)).all()
    return pd.Series(df.name.values, index=df.sub_id.values - 1)


@lru_cache(None)
def name_to_id() -> dict:
    return {n: i for i, n in names().items()}


def _map_names(df: pd.DataFrame, cols) -> pd.DataFrame:
    m = name_to_id()
    df = df.copy()
    for c in cols:
        ids = df[c].map(m)
        if ids.isna().any():
            raise ValueError(f"unmapped names in {c}: {df[c][ids.isna()].unique()[:5]}")
        df[c] = ids.astype(int)
    return df


# ------------------------------------------------------------------ judgments and fMRI
def friendship_trials() -> pd.DataFrame:
    """Friendship judgments: is `probe` friends with `target`? Columns sub, i (target), j (probe), y."""
    df = pd.read_csv(DATA / "numerictestdata.csv")
    df = df.rename(columns={"target": "i", "probe": "j", "friend_guess": "y"})
    df[["sub_id", "i", "j"]] -= 1
    return df.rename(columns={"sub_id": "sub"})[["sub", "i", "j", "y"]]


def neural() -> pd.DataFrame:
    """Pattern similarity for every face pair: sub, i, j and the two regions analysed."""
    df = pd.read_csv(DATA / "numeric_neural.csv")
    df[["sub_id", "from", "to"]] -= 1
    df = df.rename(columns={"sub_id": "sub", "from": "i", "to": "j"})
    return df[["sub", "i", "j"] + ROIS]


def visual_similarity() -> pd.DataFrame:
    """Face visual similarity (i, j, ssim, vgg). The VGG distance is negated so that larger values mean
    more similar faces, as for SSIM."""
    df = pd.read_csv(RAW / "face_images" / "visual_similarity_rdm.csv", index_col=0)
    m = name_to_id()
    df = df[df["from"].isin(m) & df["to"].isin(m)]          # the file also covers faces outside the network
    df = _map_names(df, ["from", "to"]).rename(columns={"from": "i", "to": "j"})
    df["vgg"] = -df["vgg"]
    return df[["i", "j", "ssim", "vgg"]]


# ------------------------------------------------------------------ networks
def nominations() -> np.ndarray:
    """Directed wave-2 nomination matrix: W[i, j] = 1 if i named j as a friend."""
    df = pd.read_csv(DATA / "ego_2_adjlist.csv")
    m = name_to_id()
    df = df[df["from"].isin(m) & df["to"].isin(m)]          # a few nominees are outside the 187 residents
    df = _map_names(df, ["from", "to"])
    W = np.zeros((N_NODES, N_NODES))
    W[df["from"].values, df["to"].values] = df["edge"].values
    np.fill_diagonal(W, 0)
    return W


def mutual_graph() -> np.ndarray:
    """Reciprocated friendships (both members nominated each other), binary and symmetric."""
    df = _map_names(pd.read_csv(DATA / "ego_2_mutual_network.csv"), ["from", "to"])
    A = np.zeros((N_NODES, N_NODES))
    A[df["from"].values, df["to"].values] = 1
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0)
    return A


def tie_graph() -> np.ndarray:
    """True network used by the models: i and j are tied if either nominated the other."""
    W = nominations() > 0
    return (W | W.T).astype(float)


def observed_layers() -> np.ndarray:
    """Layer tensor L[s, i, j]: the number of steps, along outgoing nominations, from subject s to the
    member who reported the tie (i, j); NaN if s cannot observe the tie. Symmetric in (i, j), with
    layer 0 on the diagonal, so that omega ** L has a unit diagonal."""
    cache = PROC / "layers.npy"
    if cache.exists():
        return np.load(cache).astype(float)
    L = np.full((N_NODES, N_NODES, N_NODES), np.nan)
    for s in range(N_NODES):
        d = pd.read_csv(DATA / "specific_obs_ao" / "alllayers" / f"{s + 1}.csv")
        a = d[["sub_id", "layer", "from", "to"]].to_numpy().astype(int)
        a[:, [0, 2, 3]] -= 1
        assert (a[:, 0] == s).all()
        L[s, a[:, 2], a[:, 3]] = a[:, 1]
        L[s, a[:, 3], a[:, 2]] = a[:, 1]
    PROC.mkdir(parents=True, exist_ok=True)
    np.save(cache, L.astype(np.float32))
    return L.astype(np.float32).astype(float)


def observed_adjacency(L_s: np.ndarray, omega: float) -> np.ndarray:
    """Subject's observed network: A = omega ** layer, with unobserved ties set to 0."""
    A = omega ** L_s
    A[np.isnan(A)] = 0.0
    return A


# ------------------------------------------------------------------ Teoh et al.'s fits
def teoh_katz_params() -> pd.DataFrame:
    """Posterior subject parameters of Teoh et al.'s hierarchical Katz model (ids already 0-indexed)."""
    df = pd.read_csv(DATA / "modeloutputs" / "KC_b1_ao4" / "KC_b1_ao4_subjpars.csv", index_col=0)
    df["sub"] = df["sub_ids"].astype(int)
    return df
