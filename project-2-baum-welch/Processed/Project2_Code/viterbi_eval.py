"""
Person 4 - R6 (final P, E, pi and their interpretation) + R8 (using the model)

Uses the team's trained model (trained_model.npz):
  * prints P, E, pi, steady state and expected stay time per hidden state
  * Viterbi decoding (written from scratch, log-space) of one test sequence
  * likelihood (scaled forward) of that sequence and of the whole test set
Run from the Project2_Code folder:
    python viterbi_eval.py          # picks a test stock that uses all states
    python viterbi_eval.py 17       # or choose the test stock yourself
Output (project-2-baum-welch/results): viterbi_stock_<idx>.png
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path(__file__).resolve().parent
PROCESSED = SRC.parent
RESULTS = SRC.parents[1] / "results"
RESULTS.mkdir(exist_ok=True)


def find(name):
    hits = list(PROCESSED.rglob(name))
    if not hits:
        sys.exit(f"Could not find {name} under {PROCESSED}")
    return hits[0]


def viterbi(obs, P, E, pi):
    """Most likely hidden-state path and its log-probability (log-space)."""
    T, N = len(obs), len(pi)
    with np.errstate(divide="ignore"):
        logP, logE, logpi = np.log(P), np.log(E), np.log(pi)
    delta = np.full((T, N), -np.inf)
    psi = np.zeros((T, N), dtype=int)
    delta[0] = logpi + logE[:, obs[0]]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + logP
        psi[t] = scores.argmax(axis=0)
        delta[t] = scores.max(axis=0) + logE[:, obs[t]]
    path = np.zeros(T, dtype=int)
    path[-1] = delta[-1].argmax()
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path, delta[-1].max()


def forward_loglik(obs, P, E, pi):
    """Scaled forward algorithm: log P(O | model)."""
    alpha = pi * E[:, obs[0]]
    c = alpha.sum()
    alpha = alpha / c
    ll = np.log(c)
    for t in range(1, len(obs)):
        alpha = (alpha @ P) * E[:, obs[t]]
        c = alpha.sum()
        alpha = alpha / c
        ll += np.log(c)
    return ll


def steady_state(P):
    w, v = np.linalg.eig(P.T)
    s = np.real(v[:, np.argmin(np.abs(w - 1))])
    return s / s.sum()


def main():
    m = np.load(find("trained_model.npz"))
    P, E, pi = m["P"], m["E"], m["pi"]
    symbols = json.load(open(find("metadata.json")))["symbols"]
    test = np.load(find("test_sequences.npy")).astype(int)
    N = len(pi)

    np.set_printoptions(precision=4, suppress=True)
    print("P =\n", P, "\nE =\n", E, "\npi =", pi)
    print("Row sums  P:", P.sum(1), " E:", E.sum(1), " pi:", pi.sum())

    # ---- R6: interpretation --------------------------------------------------
    print("\nSteady state of the hidden chain:", steady_state(P))
    print("Expected stay (days) per state:  ", 1 / (1 - np.diag(P)))
    print("\nMost likely symbols per state:")
    for i in range(N):
        top = np.argsort(E[i])[::-1][:2]
        print(f"  state {i}: " +
              ", ".join(f"{symbols[k]} ({E[i, k]:.2f})" for k in top))

    # ---- R8: Viterbi on one test sequence -----------------------------------
    if len(sys.argv) > 1:
        idx = int(sys.argv[1])
    else:  # pick the test stock whose decoded path uses all states most evenly
        counts = [np.bincount(viterbi(s, P, E, pi)[0], minlength=N)
                  for s in test]
        idx = int(np.argmax([c.min() for c in counts]))
    obs = test[idx]
    path, vlp = viterbi(obs, P, E, pi)
    ll = forward_loglik(obs, P, E, pi)
    print(f"\nTest stock #{idx} ({len(obs)} days)")
    print(f"  log P(O)            = {ll:.2f}   (forward)")
    print(f"  log P(O, best path) = {vlp:.2f}   (Viterbi)")
    print("  days spent per state:", np.bincount(path, minlength=N))
    print("  first 30 decoded states:", path[:30])

    # ---- R8: likelihood of all unseen sequences ------------------------------
    total = sum(forward_loglik(s, P, E, pi) for s in test)
    print(f"\nTest set ({test.shape[0]} stocks): average log-likelihood per "
          f"observation = {total / test.size:.4f}  "
          f"(uniform baseline = {-np.log(len(symbols)):.4f})")

    try:  # cross-check against the team's implementation
        import hmm_core as H
        print("Matches hmm_core.log_likelihood:",
              bool(np.isclose(H.log_likelihood(obs, P, E, pi), ll)))
    except Exception as e:
        print("(hmm_core cross-check skipped:", e, ")")

    # ---- plot ----------------------------------------------------------------
    fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    ax[0].step(range(len(obs)), obs, lw=0.8)
    ax[0].set_yticks(range(len(symbols)))
    ax[0].set_yticklabels(symbols)
    ax[0].set_title(f"Observations (test stock #{idx})")
    ax[1].step(range(len(path)), path, color="C3", lw=0.8)
    ax[1].set_yticks(range(N))
    ax[1].set_title("Viterbi-decoded hidden state")
    ax[1].set_xlabel("Trading day")
    plt.tight_layout()
    out = RESULTS / f"viterbi_stock_{idx}.png"
    plt.savefig(out, dpi=150)
    print("\nSaved:", out)


if __name__ == "__main__":
    main()
