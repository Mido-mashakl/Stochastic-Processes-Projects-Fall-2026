
"""HMM Initialization and Forward-Backward Implementation.

This script demonstrates parameter initialization, probability
computation, and log-likelihood evaluation using real S&P 500 data.
"""

import numpy as np
import hmm_core as H

np.set_printoptions(precision=6, suppress=True)


# Part 1: Forward and Backward Algorithm Verification

print("=" * 70)
print("PART 1: FORWARD AND BACKWARD ALGORITHMS")
print("=" * 70)

# Define the HMM parameters
pi = np.array([0.99, 0.01])

P = np.array([
    [0.99, 0.01],
    [0.01, 0.99]
])

E = np.array([
    [0.8, 0.2],
    [0.1, 0.9]
])

# Define the observation sequence
obs = [0, 1, 0]

# Validate the model parameters
H.check_params(P, E, pi)

# Apply the Forward and Backward algorithms
alpha = H.forward_unscaled(obs, P, E, pi)
beta = H.backward_unscaled(obs, P, E)

print("Forward probabilities (alpha):")
print(alpha)

print("\nBackward probabilities (beta):")
print(beta)

# Calculate the observation sequence probability
p_forward = alpha[-1].sum()
p_backward = (pi * E[:, obs[0]] * beta[0]).sum()

print(f"\nSequence probability using Forward:  {p_forward:.6f}")
print(f"Sequence probability using Backward: {p_backward:.6f}")

# Calculate the scaled log-likelihood
alpha_scaled, c = H.forward(obs, P, E, pi)

print(
    f"Scaled sequence probability: {np.exp(np.log(c).sum()):.6f}"
)
print(
    f"Log-Likelihood: {H.log_likelihood(obs, P, E, pi):.6f}"
)


# Part 2: HMM Parameter Initialization Using S&P 500 Data

print("\n" + "=" * 70)
print("PART 2: HMM INITIALIZATION ON S&P 500 DATA")
print("=" * 70)

# Load the training observation sequences
train = H.load_sequences("train")

print(f"Training dataset shape: {train.shape}")
print(f"Number of sequences: {train.shape[0]}")
print(f"Observations per sequence: {train.shape[1]}")



# Part 3: Comparing Different Initializations

# Initialize the HMM parameters using different random seeds
for seed in (0, 1, 2):

    P, E, pi = H.init_params(N=2, M=5, seed=seed)

    # Calculate the initial dataset log-likelihood
    ll = H.dataset_log_likelihood(train, P, E, pi)

    print(f"\n{'-' * 70}")
    print(f"INITIALIZATION {seed + 1} (Seed = {seed})")
    print(f"{'-' * 70}")

    print("\nInitial Distribution (pi):")
    print(pi)
    print("Sum:", pi.sum())

    print("\nTransition Matrix (P):")
    print(P)
    print("Row sums:", P.sum(axis=1))

    print("\nEmission Matrix (E):")
    print(E)
    print("Row sums:", E.sum(axis=1))

    print(f"\nInitial Dataset Log-Likelihood: {ll:,.2f}")
    print(f"Average Log-Likelihood per observation: {ll / train.size:.5f}")

print("INITIALIZATION AND PROBABILITY COMPUTATIONS COMPLETED")
