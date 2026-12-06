import numpy as np
import hmm_core as H

# 1. Compute Gamma
def compute_gamma(alpha, beta):
    """
    Calculate Gamma probabilities.
    alpha: (S, T, N)
    beta:  (S, T, N)
    Returns:
        gamma: (S, T, N)
    """
    gamma = alpha * beta
    gamma_sum = gamma.sum(axis=2, keepdims=True)
    gamma = gamma / gamma_sum
    return gamma


# 2. Compute Xi
def compute_xi(obs, alpha, beta, P, E, c):
    """
    Calculate Xi probabilities.
    obs:   (S, T)
    alpha: (S, T, N)
    beta:  (S, T, N)
    P:     (N, N)
    E:     (N, M)
    c:     (S, T)
    Returns:
        xi: (S, T-1, N, N)
    """

    S, T, N = alpha.shape

    xi = np.zeros((S, T - 1, N, N))

    for t in range(T - 1):
        next_emission = E[:, obs[:, t + 1]].T
        numerator = (
            alpha[:, t, :, None]
            * P[None, :, :]
            * (next_emission * beta[:, t + 1])[:, None, :]
        )
        xi[:, t] = numerator / c[:, t + 1, None, None]
    return xi


# 3. Update HMM Parameters
def update_parameters(obs, gamma, xi, M):
    """
    Update P, E and pi using Baum-Welch.

    obs:   (S, T)
    gamma: (S, T, N)
    xi:    (S, T-1, N, N)
    M:     number of observation symbols

    Returns:
        P_new, E_new, pi_new
    """

    S, T, N = gamma.shape

    # Update Initial Probabilities (pi)
    pi_new = gamma[:, 0, :].mean(axis=0)

    # Update Transition Matrix (P)
    xi_sum = xi.sum(axis=(0, 1))
    gamma_sum = gamma[:, :-1, :].sum(axis=(0, 1))
    P_new = xi_sum / gamma_sum[:, None]

    # Update Emission Matrix (E)
    E_new = np.zeros((N, M))

    for k in range(M):

        mask = (obs == k)

        for i in range(N):

            E_new[i, k] = gamma[:, :, i][mask].sum()

    E_new /= gamma.sum(axis=(0, 1))[:, None]

    return P_new, E_new, pi_new


# 4. Baum-Welch Algorithm
def baum_welch(
    sequences,
    P,
    E,
    pi,
    max_iter=100,
    tol=1e-4
):
    """
    Train HMM using Baum-Welch Algorithm.

    sequences: (S, T)
    P: transition matrix
    E: emission matrix
    pi: initial probabilities

    Returns:
        P, E, pi, history
    """
    sequences = np.asarray(sequences)

    history = []

    previous_ll = H.dataset_log_likelihood(
        sequences, P, E, pi
    )

    history.append(previous_ll)

    for iteration in range(max_iter):

        # E-Step: Forward and Backward
        alpha, c = H.forward_batch(
            sequences, P, E, pi
        )

        beta = H.backward_batch(
            sequences, P, E, c
        )

        
        # Calculate Gamma and Xi
        gamma = compute_gamma(alpha, beta)

        xi = compute_xi(
            sequences, alpha, beta, P, E, c
        )

        # M-Step: Update Parameters
        P_new, E_new, pi_new = update_parameters(
            sequences, gamma, xi, E.shape[1]
        )


        # Validate New Parameters
        H.check_params(P_new, E_new, pi_new)

        P, E, pi = P_new, E_new, pi_new

        # Calculate New Log-Likelihood
        current_ll = H.dataset_log_likelihood(
            sequences, P, E, pi
        )

        history.append(current_ll)

        
        improvement = current_ll - previous_ll

        print(
            f"Iteration {iteration + 1}: "
            f"Log-Likelihood = {current_ll:.6f}, "
            f"Improvement = {improvement:.8f}"
        )

        # Check for a significant decrease
        if improvement < -1e-7:
            raise RuntimeError(
                "Log-Likelihood decreased significantly. "
                "Check the Baum-Welch implementation."
            )

        # Check convergence
        if abs(improvement) < tol:
            print("Converged!")
            break

        previous_ll = current_ll


    return P, E, pi, history
