"""Cross-check our Baum-Welch (R4) against hmmlearn - comparison only.

Both implementations start from the SAME initial P, E, pi (team seed 42) and run
the same number of EM iterations on the same data. If our forward/backward,
gamma, xi and re-estimation formulas are correct, the parameters and the
log-likelihood must agree to machine precision.

hmmlearn is NOT used to train our model; it is only used here for verification.
Run (from Project2_Code):  python compare_hmmlearn.py
Requires:  pip install hmmlearn
"""
import contextlib
import io

import numpy as np

import hmm_core as H
import baum_welch as BW

try:
    from hmmlearn import hmm
except ImportError:
    raise SystemExit("hmmlearn is not installed: pip install hmmlearn")

N_STATES, N_SYMBOLS, N_ITER = 3, 5, 10
S, T = 50, 300                      # subset keeps the check fast

seqs = H.load_sequences("train")[:S, :T]
P0, E0, pi0 = H.init_params(N_STATES, N_SYMBOLS, seed=42)

# ours
with contextlib.redirect_stdout(io.StringIO()):
    P1, E1, pi1, hist = BW.baum_welch(seqs, P0, E0, pi0, max_iter=N_ITER, tol=0)

# hmmlearn, same starting point, no own initialization
m = hmm.CategoricalHMM(n_components=N_STATES, n_iter=N_ITER, tol=-np.inf,
                       init_params="", params="ste", implementation="scaling")
m.n_features = N_SYMBOLS
m.startprob_, m.transmat_, m.emissionprob_ = pi0.copy(), P0.copy(), E0.copy()
X, lengths = seqs.reshape(-1, 1), [T] * S
m.fit(X, lengths=lengths)

dP = np.abs(m.transmat_ - P1).max()
dE = np.abs(m.emissionprob_ - E1).max()
dpi = np.abs(m.startprob_ - pi1).max()
ll_ours, ll_lib = hist[-1], m.score(X, lengths=lengths)

print(f"data: {S} sequences x {T} days, N={N_STATES}, M={N_SYMBOLS}, {N_ITER} EM iterations")
print(f"max |P_ours  - P_hmmlearn|  = {dP:.2e}")
print(f"max |E_ours  - E_hmmlearn|  = {dE:.2e}")
print(f"max |pi_ours - pi_hmmlearn| = {dpi:.2e}")
print(f"log-likelihood  ours = {ll_ours:.6f}   hmmlearn = {ll_lib:.6f}")
ok = max(dP, dE, dpi) < 1e-10 and np.isclose(ll_ours, ll_lib)
print("MATCH" if ok else "MISMATCH")
