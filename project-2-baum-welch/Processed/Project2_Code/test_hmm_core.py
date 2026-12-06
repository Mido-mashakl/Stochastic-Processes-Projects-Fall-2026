"""Checks for hmm_core.py (Person 2).  Run (from Project2_Code):  python test_hmm_core.py"""
import itertools
from pathlib import Path

import numpy as np

import hmm_core as H

HERE = Path(__file__).resolve().parent
DATA = next(HERE.parent.glob("data/**/train_sequences.npy")).parent


def brute_force_loglik(obs, P, E, pi):
    """Sum over ALL hidden paths (only feasible for tiny T) -- independent check."""
    N, T = P.shape[0], len(obs)
    total = 0.0
    for path in itertools.product(range(N), repeat=T):
        p = pi[path[0]] * E[path[0], obs[0]]
        for t in range(1, T):
            p *= P[path[t - 1], path[t]] * E[path[t], obs[t]]
        total += p
    return np.log(total)


def test_init():
    for seed in range(5):
        for N, M in [(2, 5), (3, 5), (4, 3)]:
            P, E, pi = H.init_params(N, M, seed=seed)
            H.check_params(P, E, pi)
            assert np.allclose(P.sum(1), 1) and np.allclose(E.sum(1), 1) and np.isclose(pi.sum(), 1)
    # different seeds -> different starts; same seed -> identical
    a, b = H.init_params(2, 5, 1), H.init_params(2, 5, 2)
    assert not np.allclose(a[0], b[0])
    assert np.allclose(H.init_params(2, 5, 1)[1], a[1])
    # check_params must reject bad input
    try:
        H.check_params(np.array([[0.5, 0.6], [0.5, 0.5]]), a[1], a[2])
        raise SystemExit("check_params failed to reject a bad P")
    except ValueError:
        pass
    print("init: OK")


def test_vs_brute_force():
    rng = np.random.default_rng(0)
    P, E, pi = H.init_params(3, 4, seed=3, noise=0.9)
    for _ in range(5):
        obs = rng.integers(0, 4, size=6)
        want = brute_force_loglik(obs, P, E, pi)
        assert np.isclose(H.log_likelihood(obs, P, E, pi), want), (obs,)
    print("forward vs brute force (all hidden paths): OK")


def test_forward_equals_backward():
    rng = np.random.default_rng(1)
    P, E, pi = H.init_params(3, 5, seed=4, noise=0.8)
    obs = rng.integers(0, 5, size=200)
    alpha, c = H.forward(obs, P, E, pi)
    beta = H.backward(obs, P, E, c)
    # likelihood from the backward side:  P(O) = sum_i pi_i E_i(o_1) beta_1(i),
    # and beta_1 = beta_hat_1 * c_2 ... c_T
    ll_f = np.log(c).sum()
    ll_b = np.log((pi * E[:, obs[0]] * beta[0]).sum()) + np.log(c[1:]).sum()
    assert np.isclose(ll_f, ll_b), (ll_f, ll_b)
    # gamma rows sum to 1 at every t; xi sums to 1 at every t
    gamma = alpha * beta
    assert np.allclose(gamma.sum(1), 1)
    xi = (alpha[:-1, :, None] * P[None] * (E[:, obs[1:]].T * beta[1:])[:, None, :]) / c[1:, None, None]
    assert np.allclose(xi.sum((1, 2)), 1)
    assert np.allclose(xi.sum(2), gamma[:-1])  # marginal of xi over j is gamma_t
    print("forward == backward likelihood, gamma/xi consistent: OK")


def test_lecture_version_matches_scaled():
    """Doctor's unscaled alpha/beta  ==  scaled alpha_hat/beta_hat (after un-scaling)."""
    rng = np.random.default_rng(2)
    P, E, pi = H.init_params(3, 5, seed=7, noise=0.8)
    obs = rng.integers(0, 5, size=30)
    a_u, b_u = H.forward_unscaled(obs, P, E, pi), H.backward_unscaled(obs, P, E)
    a_s, c = H.forward(obs, P, E, pi)
    b_s = H.backward(obs, P, E, c)
    assert np.allclose(a_u, a_s * np.cumprod(c)[:, None])
    assert np.allclose(b_u, b_s * np.concatenate([np.cumprod(c[:0:-1])[::-1], [1.0]])[:, None])
    assert np.isclose(a_u[-1].sum(), np.exp(np.log(c).sum()))
    assert np.isclose(a_u[-1].sum(), (pi * E[:, obs[0]] * b_u[0]).sum())
    # the doctor's worked example (notes: P(O) from alpha_3 and from beta_1)
    pi2, P2 = np.array([0.99, 0.01]), np.array([[0.99, 0.01], [0.01, 0.99]])
    E2 = np.array([[0.8, 0.2], [0.1, 0.9]])
    b2 = H.backward_unscaled([0, 1, 0], P2, E2)
    assert np.allclose(b2[1], [0.793, 0.107]) and np.allclose(b2[0], [0.157977, 0.096923])
    print("lecture (unscaled) version == scaled version; doctor's example beta values: OK")


def test_batch_matches_single():
    obs = np.load(DATA / "train_sequences.npy")[:20, :300].astype(int)
    P, E, pi = H.init_params(2, 5, seed=0)
    al, c = H.forward_batch(obs, P, E, pi)
    be = H.backward_batch(obs, P, E, c)
    for s in range(obs.shape[0]):
        a1, c1 = H.forward(obs[s], P, E, pi)
        b1 = H.backward(obs[s], P, E, c1)
        assert np.allclose(al[s], a1) and np.allclose(c[s], c1) and np.allclose(be[s], b1)
    tot = H.dataset_log_likelihood(obs, P, E, pi)
    assert np.isclose(tot, sum(H.log_likelihood(o, P, E, pi) for o in obs))
    assert np.isclose(tot, H.dataset_log_likelihood(list(obs), P, E, pi))
    print("batched == single-sequence: OK")


def test_real_data():
    train = np.load(DATA / "train_sequences.npy").astype(int)
    S, T = train.shape
    P, E, pi = H.init_params(2, 5, seed=0)
    alpha, c = H.forward_batch(train, P, E, pi)
    assert np.isfinite(c).all() and (c > 0).all()      # no underflow on T = 1006
    ll = np.log(c).sum()
    # sanity: a model can't beat the empirical iid entropy by much, and must beat
    # nothing-at-all; near-uniform start should be ~ -S*T*log(5)
    print(f"real data ({S} x {T}): total loglik {ll:,.1f}, per observation {ll / (S * T):.4f} "
          f"(uniform = {-np.log(5):.4f})")
    # naive (unscaled) forward really does underflow -> shows why scaling is needed
    a = pi * E[:, train[0, 0]]
    for t in range(1, T):
        a = (a @ P) * E[:, train[0, t]]
    print(f"unscaled forward on one stock: P(O) = {a.sum():.3e}  (scaled gives log = "
          f"{H.log_likelihood(train[0], P, E, pi):.1f})")


if __name__ == "__main__":
    test_init()
    test_vs_brute_force()
    test_forward_equals_backward()
    test_lecture_version_matches_scaled()
    test_batch_matches_single()
    test_real_data()
    print("ALL TESTS PASSED")
