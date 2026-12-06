"""
Person 4 - R5 (convergence) + R7 (different initializations)

Runs the team's Baum-Welch (baum_welch.py / hmm_core.py) on the full training
set from three different initializations:
  team_seed42   the initialization used in train_real_data.py (team's model)
  near_uniform  almost uniform + small noise
  random_seed1  random Dirichlet rows

Same stopping rule for all runs: stop when the gain in TOTAL log-likelihood is
below 1e-8 x (number of observations), or after MAX_ITER iterations.

Outputs (project-2-baum-welch/results):
  convergence_plot.png, init_comparison.json
Run from the Project2_Code folder:   python convergence_inits.py
"""
import sys, json, time
from itertools import permutations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import hmm_core as H
import baum_welch as BW

N_STATES, N_SYMBOLS = 3, 5
MAX_ITER = 5000  # high enough that every run stops on the tolerance (slowest needs ~2850)
TOL_PER_OBS = 1e-8

SRC = Path(__file__).resolve().parent
PROCESSED = SRC.parent
RESULTS = SRC.parents[1] / "results"
RESULTS.mkdir(exist_ok=True)


def find(name):
    hits = list(PROCESSED.rglob(name))
    if not hits:
        sys.exit(f"Could not find {name} under {PROCESSED}")
    return hits[0]


def norm(M):
    return M / M.sum(axis=1, keepdims=True)


def make_inits():
    inits = {"team_seed42": H.init_params(N_STATES, N_SYMBOLS, seed=42)}

    rng = np.random.default_rng(0)
    inits["near_uniform"] = (
        norm(1 + 0.1 * rng.random((N_STATES, N_STATES))),
        norm(1 + 0.1 * rng.random((N_STATES, N_SYMBOLS))),
        np.ones(N_STATES) / N_STATES,
    )

    rng = np.random.default_rng(1)
    inits["random_seed1"] = (
        rng.dirichlet(np.ones(N_STATES), N_STATES),
        rng.dirichlet(np.ones(N_SYMBOLS), N_STATES),
        rng.dirichlet(np.ones(N_STATES)),
    )
    return {k: tuple(np.asarray(x, dtype=float) for x in v)
            for k, v in inits.items()}


def align(P, E, pi, E_ref):
    """Relabel states so they best match the reference run (label switching)."""
    best = min(permutations(range(len(pi))),
               key=lambda p: np.abs(E[list(p)] - E_ref).sum())
    p = list(best)
    return P[np.ix_(p, p)], E[p], pi[p]


def main():
    train = np.load(find("train_sequences.npy")).astype(int)
    test = np.load(find("test_sequences.npy")).astype(int)
    tol = TOL_PER_OBS * train.size
    print(f"train {train.shape}, test {test.shape}, max_iter={MAX_ITER}, "
          f"tol={tol:.3g} on total LL ({TOL_PER_OBS:.0e} per observation)\n")

    runs = {}
    for name, (P0, E0, pi0) in make_inits().items():
        assert np.allclose(P0.sum(1), 1) and np.allclose(E0.sum(1), 1) \
            and np.isclose(pi0.sum(), 1), "initial parameters must be normalized"
        t0 = time.time()
        P, E, pi, hist = BW.baum_welch(train, P0, E0, pi0,
                                       max_iter=MAX_ITER, tol=tol)
        hist = np.asarray(hist, dtype=float)
        iters = len(hist) - 1
        runs[name] = dict(
            init=(P0, E0, pi0), P=P, E=E, pi=pi, hist=hist / train.size,
            iters=iters,
            stop="max_iter" if iters >= MAX_ITER else "tol reached",
            test_ll=H.dataset_log_likelihood(test, P, E, pi) / test.size,
        )
        print(f"[{name}] done in {time.time() - t0:.0f}s\n")

    # does the team_seed42 run reproduce the team's saved model?
    try:
        m = np.load(find("trained_model.npz"))
        r = runs["team_seed42"]
        print("team_seed42 vs trained_model.npz  max|diff|  "
              f"P: {np.abs(r['P'] - m['P']).max():.2e}  "
              f"E: {np.abs(r['E'] - m['E']).max():.2e}  "
              f"pi: {np.abs(r['pi'] - m['pi']).max():.2e}\n")
    except Exception as e:
        print("(comparison with trained_model.npz skipped:", e, ")\n")

    # ---- R7 comparison table -------------------------------------------------
    print("%-14s %6s %14s %14s  %s" %
          ("init", "iters", "train LL/obs", "test LL/obs", "stop reason"))
    for n, r in runs.items():
        print("%-14s %6d %14.6f %14.6f  %s" %
              (n, r["iters"], r["hist"][-1], r["test_ll"], r["stop"]))
    print(f"(uniform baseline = {-np.log(N_SYMBOLS):.4f})")

    ref = "team_seed42"
    print(f"\nMax |difference| vs '{ref}' after matching state labels:")
    for n, r in runs.items():
        P, E, pi = align(r["P"], r["E"], r["pi"], runs[ref]["E"])
        print("  %-14s P: %.4f   E: %.4f   pi: %.4f" % (
            n, np.abs(P - runs[ref]["P"]).max(),
            np.abs(E - runs[ref]["E"]).max(),
            np.abs(pi - runs[ref]["pi"]).max()))

    np.set_printoptions(precision=4, suppress=True)
    for n, r in runs.items():
        print(f"\n===== {n}: final parameters =====")
        print("P =\n", r["P"], "\nE =\n", r["E"], "\npi =", r["pi"])

    # ---- R5 plot -------------------------------------------------------------
    plt.figure(figsize=(8, 4.5))
    for n, r in runs.items():
        plt.plot(r["hist"], label=n)
    plt.xlabel("Iteration")
    plt.ylabel("Average log-likelihood per observation")
    plt.title("Baum-Welch: log-likelihood vs iteration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "convergence_plot.png", dpi=150)

    out = {n: dict(iterations=r["iters"], stop_reason=r["stop"],
                   train_ll_per_obs=float(r["hist"][-1]),
                   test_ll_per_obs=float(r["test_ll"]),
                   initial_P=r["init"][0].tolist(),
                   initial_E=r["init"][1].tolist(),
                   initial_pi=r["init"][2].tolist(),
                   P=r["P"].tolist(), E=r["E"].tolist(), pi=r["pi"].tolist(),
                   ll_per_obs_history=r["hist"].tolist())
           for n, r in runs.items()}
    json.dump(out, open(RESULTS / "init_comparison.json", "w"), indent=2)
    print("\nSaved:", RESULTS / "convergence_plot.png")
    print("Saved:", RESULTS / "init_comparison.json")


if __name__ == "__main__":
    main()
