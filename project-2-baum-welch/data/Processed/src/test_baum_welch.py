import numpy as np
import hmm_core as H
import baum_welch as BW

# Test Data
def create_test_data():

    # 3 sequences, each with 8 observations
    sequences = np.array([
        [0, 1, 1, 2, 0, 1, 2, 2],
        [2, 2, 1, 0, 0, 1, 1, 2],
        [0, 0, 1, 1, 2, 2, 1, 0]
    ])

    N = 2
    M = 3

    P, E, pi = H.init_params(N, M, seed=42)

    return sequences, P, E, pi


# Test 1: Gamma
def test_gamma():

    sequences, P, E, pi = create_test_data()

    alpha, c = H.forward_batch(sequences, P, E, pi)
    beta = H.backward_batch(sequences, P, E, c)

    gamma = BW.compute_gamma(alpha, beta)

    assert gamma.shape == (3, 8, 2)

    # Probabilities must sum to 1
    assert np.allclose(gamma.sum(axis=2), 1)

    print("Test Gamma: PASSED")


# Test 2: Xi
def test_xi():

    sequences, P, E, pi = create_test_data()

    alpha, c = H.forward_batch(sequences, P, E, pi)
    beta = H.backward_batch(sequences, P, E, c)

    xi = BW.compute_xi(
        sequences, alpha, beta, P, E, c
    )

    assert xi.shape == (3, 7, 2, 2)

    # All transition probabilities must sum to 1
    assert np.allclose(xi.sum(axis=(2, 3)), 1)

    print("Test Xi: PASSED")


# Test 3: Update Parameters
def test_update_parameters():

    sequences, P, E, pi = create_test_data()

    alpha, c = H.forward_batch(sequences, P, E, pi)
    beta = H.backward_batch(sequences, P, E, c)

    gamma = BW.compute_gamma(alpha, beta)

    xi = BW.compute_xi(
        sequences, alpha, beta, P, E, c
    )
    P_new, E_new, pi_new = BW.update_parameters(
        sequences, gamma, xi, M=3
    )
    # Check parameter shapes
    assert P_new.shape == (2, 2)
    assert E_new.shape == (2, 3)
    assert pi_new.shape == (2,)

    # Check probability distributions
    H.check_params(P_new, E_new, pi_new)

    print("Test Update Parameters: PASSED")


# Test 4: Complete Baum-Welch
def test_baum_welch():
    sequences, P, E, pi = create_test_data()

    P_new, E_new, pi_new, history = BW.baum_welch(
        sequences,
        P,
        E,
        pi,
        max_iter=20,
        tol=1e-6
    )
    # Check final parameters
    H.check_params(P_new, E_new, pi_new)
    # Check likelihood history
    assert len(history) >= 2
    assert np.all(np.isfinite(history))
    # Log-likelihood should not decrease significantly
    assert np.all(np.diff(history) >= -1e-7)

    print("Test Baum-Welch: PASSED")


# Run All Tests
if __name__ == "__main__":
    test_gamma()
    test_xi()
    test_update_parameters()
    test_baum_welch()
    print("\nAll tests passed successfully!")
