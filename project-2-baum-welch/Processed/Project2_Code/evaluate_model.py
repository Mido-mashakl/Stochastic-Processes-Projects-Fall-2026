
import numpy as np
import hmm_core as H

# 1. Load Test Data
test_sequences = H.load_sequences("test")
train_sequences = H.load_sequences("train")

# 2. Load Trained Parameters
from pathlib import Path
model = np.load(Path(__file__).resolve().parent / "trained_model.npz")

P = model["P"]
E = model["E"]
pi = model["pi"]

# 3. Validate Parameters
H.check_params(P, E, pi)

# 4. Evaluate on Test Data
test_ll = H.dataset_log_likelihood(
    test_sequences, P, E, pi
)

train_ll = H.dataset_log_likelihood(
    train_sequences, P, E, pi
)

print("Train Average Log-Likelihood:", train_ll / train_sequences.size)
print("Test Average Log-Likelihood:", test_ll / test_sequences.size)

print(
    "Average Log-Likelihood per observation:",
    test_ll / test_sequences.size
)
