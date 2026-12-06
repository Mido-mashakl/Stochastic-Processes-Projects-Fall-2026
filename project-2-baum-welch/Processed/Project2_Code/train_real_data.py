import numpy as np
import hmm_core as H
import baum_welch as BW

# 1. Load Training Data
sequences = H.load_sequences("train")

# 2. Define HMM dimensions
N = 3  # Number of hidden states
M = 5  # Number of observation symbols

# 3. Initialize Parameters
P, E, pi = H.init_params(N, M, seed=42)

print("Initial Parameters:")
print("P:\n", P)
print("E:\n", E)
print("pi:\n", pi)

# 4. Train Baum-Welch
P, E, pi, history = BW.baum_welch(
    sequences,
    P,
    E,
    pi,
    max_iter=5000,                 # same rule as convergence_inits.py:
    tol=1e-8 * sequences.size      # stop when gain in total LL < 1e-8 per observation
)

if len(history) - 1 >= 5000:
    print("WARNING: stopped at max_iter before reaching the tolerance")

# 5. Validate Final Parameters
H.check_params(P, E, pi)

from pathlib import Path
np.savez(
    Path(__file__).resolve().parent / "trained_model.npz",
    P=P,
    E=E,
    pi=pi
)

print("Model saved successfully!")

print("\nTraining Completed!")
print("Final P:\n", P)
print("Final E:\n", E)
print("Final pi:\n", pi)
print("\nState Usage:")
print("Initial probabilities:", pi)

print("\nInitial Log-Likelihood:", history[0])
print("Final Log-Likelihood:", history[-1])
print("Total Iterations:", len(history) - 1)

print("All parameters are valid!")
alpha, c = H.forward_batch(sequences, P, E, pi)
beta = H.backward_batch(sequences, P, E, c)

gamma = BW.compute_gamma(alpha, beta)

print("\nAverage State Usage:")
print(gamma.mean(axis=(0, 1)))

# State Usage per Sequence
sequence_usage = gamma.mean(axis=1)

print("\nState Usage per Sequence:")
print("First 10 Sequences:")
print(sequence_usage[:10])

print("\nAverage Usage Across All Sequences:")
print(sequence_usage.mean(axis=0))

print("\nMinimum Usage:")
print(sequence_usage.min(axis=0))

print("\nMaximum Usage:")
print(sequence_usage.max(axis=0))