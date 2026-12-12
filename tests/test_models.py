import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pytest

from netknow import katz, stats


def barbell(k=5):
    """Two k-cliques joined by one edge, with a unit diagonal."""
    n = 2 * k
    A = np.zeros((n, n))
    A[:k, :k] = 1
    A[k:, k:] = 1
    A[k - 1, k] = A[k, k - 1] = 1
    np.fill_diagonal(A, 1)
    return A


def test_katz_matches_walk_sum():
    A = barbell()
    g = 0.5
    lam = np.max(np.abs(np.linalg.eigvalsh(A)))
    walks = sum(np.linalg.matrix_power(g / lam * A, p) for p in range(200))
    assert np.allclose(katz.katz(A, g), walks)


def test_fit_grid_finds_true_cell():
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1 + 2 * x)))).astype(float)
    G = rng.normal(size=(3, 4, n)).astype(np.float32)
    G[1, 2] = x
    f = katz.fit_grid(G, y)
    assert (f["ga"], f["oi"]) == (1, 2)
    assert abs(f["beta"][1] / f["sd"] - 2) < 0.3


def test_pair_folds_keep_pairs_together():
    df = pd.DataFrame(dict(sub=[0, 0, 1, 1, 2], i=[1, 2, 2, 3, 1], j=[2, 1, 1, 4, 2]))
    f = stats.pair_folds(df, 3, seed=0)
    assert f[0] == f[1] == f[2] == f[4]        # pair {1, 2}: every subject, both orders


def test_ego_distance_follows_outgoing_nominations():
    pytest.importorskip("torch")
    from netknow import gnn
    W = np.zeros((4, 4))
    W[0, 1] = W[1, 2] = 1                      # 0 -> 1 -> 2; 3 unreachable
    assert list(gnn.ego_distance(W, 0)) == [0, 1, 2, 3]


def test_procrustes_recovers_rotation():
    pytest.importorskip("torch")
    from netknow import gnn
    rng = np.random.default_rng(1)
    E = rng.normal(size=(30, 5))
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    R = gnn.procrustes(E, E @ Q)
    assert np.allclose(E @ R, E @ Q, atol=1e-8)
    assert np.allclose((E @ R) @ (E @ R).T, E @ E.T, atol=1e-8)


def test_gnn_is_symmetric_and_learns():
    torch = pytest.importorskip("torch")
    from netknow import gnn
    A = barbell(5)
    W_out = A - np.eye(10)
    parts = [gnn.subject_graph(A, gnn.ego_distance(W_out, s)) for s in (0, 7)]
    tensors = {k: torch.as_tensor(np.stack([p[n] for p in parts])) for n, k in enumerate(["A_hat", "X", "Wt"])}
    iu = np.triu_indices(10, 1)
    sidx = np.repeat([0, 1], len(iu[0]))
    i, j = np.tile(iu[0], 2), np.tile(iu[1], 2)
    y = A[i, j].astype(np.float32)             # 'friends' = true tie
    tensors |= dict(sidx=torch.as_tensor(sidx), i=torch.as_tensor(i), j=torch.as_tensor(j), y=torch.as_tensor(y))
    torch.manual_seed(0)
    m = gnn.PairGNN(2, hidden=8, layers=2, in_dim=gnn.N_DIST)
    assert np.allclose(gnn.predict(m, tensors, sidx, i, j), gnn.predict(m, tensors, sidx, j, i), atol=1e-6)
    m, _, _ = gnn.train(tensors, np.arange(len(y)), None, hidden=8, layers=2, max_epochs=300, lr=1e-2)
    p = gnn.predict(m, tensors, sidx, i, j)
    assert p[y == 1].mean() > p[y == 0].mean() + 1


def test_gnn_size():
    pytest.importorskip("torch")
    from netknow import gnn
    assert gnn.PairGNN(100).n_shared() == 8930
    assert gnn.PairGNN(100, layers=0).n_shared() < 8930
