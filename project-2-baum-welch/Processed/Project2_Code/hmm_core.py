'''hmm_core.py
 Initialization and Forward/Backward algorithms

 N = number of hidden states, M = number of observation symbols (0 .. M-1)
 P[i, j]  = prob of going from state i to state j      shape (N, N)
 E[i, k]  = prob of state i giving symbol k            shape (N, M)
 pi[i]    = prob of starting in state i                shape (N,)
 one sequence = 1-D array of length T
 dataset = 2-D array (S, T) or a list of 1-D arrays

 Scaling:
 for long sequences (T = 1006) alpha and beta become so small that they
 turn into 0, so after each step we divide by c_t (the sum of alpha at time t).
   alpha_hat_t = alpha_t / (c_1 ... c_t)
   beta_hat_t  = beta_t / (c_{t+1} ... c_T)
   log P(O) = sum of log(c_t)
 with the scaled values:
   gamma_t(i) = alpha_hat_t(i) * beta_hat_t(i)
   xi_t(i, j) = alpha_hat_t(i) * P[i, j] * E[j, o_{t+1}] * beta_hat_{t+1}(j) / c_{t+1}
'''

from __future__ import annotations
from pathlib import Path
import numpy as np


# ---------- loading the data ----------

def load_sequences(split: str = "train") -> np.ndarray:
    """Load the observation sequences (values 0 to 4).
    split: "train" (470 x 1006), "test" (470 x 252) or "market" (1258,)
    """
    names = {"train": "train_sequences.npy", "test": "test_sequences.npy",
             "market": "market_sequence.npy"}
    root = Path(__file__).resolve().parents[1] / "data"
    hits = list(root.glob(f"**/processed_kaggle/{names[split]}"))
    if not hits:
        raise FileNotFoundError(f"{names[split]} not found under {root}")
    return np.load(hits[0]).astype(int)


# ---------- initialization ----------

def normalize_rows(A: np.ndarray) -> np.ndarray:
    """Make every row sum to 1."""
    A = np.asarray(A, dtype=float)
    return A / A.sum(axis=-1, keepdims=True)


def check_params(P, E, pi, tol: float = 1e-8) -> None:
    """Check that P, E and pi are valid probabilities."""
    P, E, pi = np.asarray(P), np.asarray(E), np.asarray(pi)
    N = P.shape[0]
    if P.shape != (N, N) or E.shape[0] != N or pi.shape != (N,):
        raise ValueError(f"bad shapes: P{P.shape} E{E.shape} pi{pi.shape}")
    for name, A in (("P", P), ("E", E), ("pi", pi)):
        if (A < 0).any():
            raise ValueError(f"{name} has negative entries")
    if not np.allclose(P.sum(axis=1), 1, atol=tol):
        raise ValueError(f"rows of P do not sum to 1: {P.sum(axis=1)}")
    if not np.allclose(E.sum(axis=1), 1, atol=tol):
        raise ValueError(f"rows of E do not sum to 1: {E.sum(axis=1)}")
    if not np.isclose(pi.sum(), 1, atol=tol):
        raise ValueError(f"pi does not sum to 1: {pi.sum()}")


def init_params(N: int, M: int, seed: int | None = 0, noise: float = 0.2):
    """Initial P, E, pi: close to uniform with a small random change.
    If everything is exactly uniform, the states stay identical in
    Baum-Welch, so the noise is needed. A different seed gives a
    different starting point.
    """
    if not 0 <= noise < 1:
        raise ValueError("noise must be in [0, 1)")
    rng = np.random.default_rng(seed)

    def jitter(shape):
        base = np.full(shape, 1.0 / shape[-1])
        return normalize_rows(base * (1 + noise * rng.uniform(-1, 1, size=shape)))

    P, E, pi = jitter((N, N)), jitter((N, M)), jitter((N,))
    check_params(P, E, pi)
    return P, E, pi


def init_manual(P, E, pi):
    """Use our own values for P, E, pi (rows are normalized and checked)."""
    P, E, pi = normalize_rows(P), normalize_rows(E), normalize_rows(np.asarray(pi, float))
    check_params(P, E, pi)
    return P, E, pi


# ---------- forward and backward (one sequence, scaled) ----------

def forward(obs, P, E, pi):
    """Scaled forward algorithm.
    Returns alpha_hat (T, N) and the scale factors c (T,).
    """
    obs = np.asarray(obs)
    T, N = len(obs), P.shape[0]
    alpha = np.empty((T, N))
    c = np.empty(T)

    # t = 0
    a = pi * E[:, obs[0]]
    c[0] = a.sum()
    alpha[0] = a / c[0]

    # t = 1 .. T-1
    for t in range(1, T):
        a = (alpha[t - 1] @ P) * E[:, obs[t]]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c


def backward(obs, P, E, c):
    """Scaled backward algorithm (uses c from forward).
    Returns beta_hat (T, N).
    """
    obs = np.asarray(obs)
    T, N = len(obs), P.shape[0]
    beta = np.empty((T, N))
    beta[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = (P @ (E[:, obs[t + 1]] * beta[t + 1])) / c[t + 1]
    return beta


def forward_unscaled(obs, P, E, pi):
    """Forward algorithm from the lecture (no scaling).
    Only good for short sequences, for T around 1000 it gives 0.
    """
    obs = np.asarray(obs)
    T, N = len(obs), P.shape[0]
    alpha = np.empty((T, N))
    alpha[0] = pi * E[:, obs[0]]
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ P) * E[:, obs[t]]
    return alpha          # P(O) = alpha[-1].sum()


def backward_unscaled(obs, P, E):
    """Backward algorithm from the lecture (no scaling)."""
    obs = np.asarray(obs)
    T, N = len(obs), P.shape[0]
    beta = np.empty((T, N))
    beta[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = P @ (E[:, obs[t + 1]] * beta[t + 1])
    return beta           # P(O) = sum(pi * E[:, o_1] * beta[0])


# ---------- log-likelihood ----------

def log_likelihood(obs, P, E, pi) -> float:
    """log P(obs) for one sequence = sum of log(c_t)."""
    _, c = forward(obs, P, E, pi)
    return float(np.log(c).sum())


def dataset_log_likelihood(sequences, P, E, pi) -> float:
    """Total log-likelihood of all sequences."""
    if isinstance(sequences, np.ndarray) and sequences.ndim == 2:
        _, c = forward_batch(sequences, P, E, pi)
        return float(np.log(c).sum())
    return float(sum(log_likelihood(o, P, E, pi) for o in sequences))


# ---------- batch versions (all sequences at once, faster) ----------

def forward_batch(obs, P, E, pi):
    """Same as forward but for a 2-D array obs of shape (S, T).
    Returns alpha_hat (S, T, N) and c (S, T).
    """
    obs = np.asarray(obs)
    S, T = obs.shape
    N = P.shape[0]
    alpha = np.empty((S, T, N))
    c = np.empty((S, T))

    a = pi[None, :] * E[:, obs[:, 0]].T
    c[:, 0] = a.sum(axis=1)
    alpha[:, 0] = a / c[:, 0:1]
    for t in range(1, T):
        a = (alpha[:, t - 1] @ P) * E[:, obs[:, t]].T
        c[:, t] = a.sum(axis=1)
        alpha[:, t] = a / c[:, t:t + 1]
    return alpha, c


def backward_batch(obs, P, E, c):
    """Same as backward but for a 2-D array obs of shape (S, T)."""
    obs = np.asarray(obs)
    S, T = obs.shape
    N = P.shape[0]
    beta = np.empty((S, T, N))
    beta[:, T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[:, t] = ((E[:, obs[:, t + 1]].T * beta[:, t + 1]) @ P.T) / c[:, t + 1:t + 2]
    return beta