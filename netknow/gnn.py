"""Graph neural network of friendship judgments.

One network is shared by all subjects. Subject s contributes their observed network A_s (the graph
that messages pass over) and node features; the network maps every pair of people to a score, and the
subject's judgment is

    logit P_s(yes | i, j) = a0 + a_s + exp(c_s) * score_s(i, j),

with a bias a_s and a log gain c_s per subject, both shrunk towards the group by an L2 penalty.

    h0      = Linear(x)
    h_{l+1} = h_l + dropout(ReLU(W_self h_l + W_nb A_hat h_l))      (residual, `layers` times)
    score   = MLP([h_i * h_j, |h_i - h_j|, w_ij])                    (symmetric in i and j)

A_hat = D^-1/2 W D^-1/2 is the observed network without self-loops. With layers = 0 the model has no
message passing and sees the network only through the node features and the direct tie w_ij.

Node features (one model per option):
  visibility  each person's spectral coordinates in the true network x omega_s ** (distance from s)
  perceived   spectral coordinates of the subject's observed network, rotated onto the true
              network's coordinates by orthogonal Procrustes
  distance    one-hot distance from the subject (0, 1, ..., 5+)
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components, shortest_path
from torch import nn

N_DIST = 6          # one-hot distance buckets 0, 1, 2, 3, 4, 5+
K_SPEC = 16         # number of spectral coordinates


# ------------------------------------------------------------------ inputs
def ego_distance(W_out: np.ndarray, s: int) -> np.ndarray:
    """Steps from s to every person along outgoing nominations; unreachable = largest distance + 1."""
    d = shortest_path(W_out > 0, unweighted=True, directed=True, indices=s)
    d[~np.isfinite(d)] = d[np.isfinite(d)].max() + 1
    return d


def subject_graph(A: np.ndarray, d_ego: np.ndarray):
    """(A_hat, one-hot distance features, tie weights) for one subject's observed network A."""
    W = A.copy()
    np.fill_diagonal(W, 0)
    deg = W.sum(1)
    inv = np.where(deg > 0, 1 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    A_hat = inv[:, None] * W * inv[None, :]
    X = np.zeros((A.shape[0], N_DIST))
    X[np.arange(A.shape[0]), np.minimum(d_ego, N_DIST - 1).astype(int)] = 1
    return A_hat.astype(np.float32), X.astype(np.float32), W.astype(np.float32)


def giant_component(W: np.ndarray) -> np.ndarray:
    G = W.copy()
    np.fill_diagonal(G, 0)
    _, lab = connected_components(G > 0, directed=False)
    return lab == np.bincount(lab).argmax()


def spectral_embedding(W: np.ndarray, k: int = K_SPEC) -> tuple[np.ndarray, np.ndarray]:
    """Top-k eigenvectors of D^-1/2 W D^-1/2 (self-loops removed) on the giant component, scaled by
    sqrt(component size). Returns (E (N, k), zero outside the component; component mask)."""
    W = W.copy()
    np.fill_diagonal(W, 0)
    gc = giant_component(W)
    nodes = np.flatnonzero(gc)
    Wg = W[np.ix_(nodes, nodes)]
    inv = 1 / np.sqrt(np.maximum(Wg.sum(1), 1e-12))
    mu, U = np.linalg.eigh(inv[:, None] * Wg * inv[None, :])
    U = U[:, np.argsort(-mu)[:k]]
    E = np.zeros((W.shape[0], k))
    E[gc] = U * np.sqrt(gc.sum())
    return E, gc


def procrustes(E: np.ndarray, E_ref: np.ndarray) -> np.ndarray:
    """Orthogonal R minimising ||E R - E_ref||. E R keeps every distance and inner product of E."""
    U, _, Vt = np.linalg.svd(E.T @ E_ref)
    return U @ Vt


def perceived_embedding(A: np.ndarray, E_true: np.ndarray, k: int = K_SPEC) -> np.ndarray:
    E, gc = spectral_embedding(A, k)
    return E @ procrustes(E[gc], E_true[gc])


def visibility_embedding(E_true: np.ndarray, d_ego: np.ndarray, omega: float) -> np.ndarray:
    return E_true * (omega ** d_ego)[:, None]


# ------------------------------------------------------------------ model
class PairGNN(nn.Module):
    def __init__(self, n_subjects: int, hidden: int = 32, layers: int = 3, dropout: float = 0.1,
                 in_dim: int = K_SPEC):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.self_w = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.nb_w = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.read = nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.a0 = nn.Parameter(torch.tensor(-2.5))
        self.da = nn.Embedding(n_subjects, 1)        # subject bias a_s
        self.dc = nn.Embedding(n_subjects, 1)        # subject log gain c_s
        nn.init.zeros_(self.da.weight)
        nn.init.zeros_(self.dc.weight)

    def node_embed(self, A_hat, X):
        """A_hat (S, N, N), X (S, N, F) -> node embeddings (S, N, H)."""
        h = self.inp(X)
        for ws, wn in zip(self.self_w, self.nb_w):
            h = h + self.drop(torch.relu(ws(h) + wn(A_hat @ h)))
        return h

    def forward(self, A_hat, X, Wt, sidx, i, j):
        """Log-odds of 'yes' for trials (subject row sidx, people i and j)."""
        H = self.node_embed(A_hat, X)
        hi, hj = H[sidx, i], H[sidx, j]
        z = torch.cat([hi * hj, (hi - hj).abs(), Wt[sidx, i, j].unsqueeze(1)], 1)
        score = self.read(z).squeeze(1)
        return self.a0 + self.da(sidx).squeeze(1) + torch.exp(self.dc(sidx).squeeze(1)) * score

    def subject_penalty(self):
        return (self.da.weight ** 2).sum() + (self.dc.weight ** 2).sum()

    def n_shared(self) -> int:
        """Number of weights shared by all subjects (everything except a_s and c_s)."""
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith(("da.", "dc.")))


def train(data: dict, train_idx: np.ndarray, val_idx: np.ndarray, seed: int = 0, hidden: int = 32,
          layers: int = 3, lr: float = 3e-3, wd: float = 1e-4, subject_l2: float = 1e-2,
          max_epochs: int = 3000, patience: int = 150, eval_every: int = 10, device: str = "cpu"):
    """Full-batch Adam on the training trials, early stopping on the validation trials.

    data: tensors A_hat, X, Wt, sidx, i, j, y. Returns (model with the best validation weights,
    best epoch, whether training ran to max_epochs without stopping early)."""
    torch.manual_seed(seed)
    data = {k: v.to(device) for k, v in data.items()}
    model = PairGNN(data["A_hat"].shape[0], hidden, layers, in_dim=data["X"].shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.BCEWithLogitsLoss()
    tr = torch.as_tensor(train_idx, device=device)
    va = None if val_idx is None or len(val_idx) == 0 else torch.as_tensor(val_idx, device=device)
    best, best_ep, best_state, bad = np.inf, 0, None, 0
    stopped_early = False
    for ep in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(data["A_hat"], data["X"], data["Wt"], data["sidx"][tr], data["i"][tr], data["j"][tr])
        loss = lossf(out, data["y"][tr]) + subject_l2 * model.subject_penalty() / len(tr)
        loss.backward()
        opt.step()
        if va is not None and ep % eval_every == 0:
            model.eval()
            with torch.no_grad():
                v = lossf(model(data["A_hat"], data["X"], data["Wt"], data["sidx"][va], data["i"][va],
                                data["j"][va]), data["y"][va]).item()
            if v < best - 1e-5:
                best, best_ep, bad = v, ep, 0
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
            else:
                bad += eval_every
                if bad >= patience:
                    stopped_early = True
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, (best_ep if va is not None else max_epochs), not stopped_early


@torch.no_grad()
def predict(model, data: dict, sidx, i, j) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    d = {k: data[k].to(dev) for k in ("A_hat", "X", "Wt")}
    return model(d["A_hat"], d["X"], d["Wt"], torch.as_tensor(sidx, device=dev),
                 torch.as_tensor(i, device=dev), torch.as_tensor(j, device=dev)).cpu().numpy()
