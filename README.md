# Stochastic Processes Projects — Fall 2026

This repository contains two independent projects applying Markov Models to real-world sequential data.

## Projects Overview

### Project 1 — Markov Chain Application: Seattle Weather Analysis

A three-state Markov Chain model used to analyze daily weather patterns in Seattle.

- States: Sunny, Cloudy, Rainy.
- Dataset: Historical daily weather observations.
- Main topics: Transition probabilities, state-transition diagrams, n-step transition matrices, steady-state distribution, and absorption analysis.

### Project 2 — Learning HMM Parameters with the Baum–Welch Algorithm

A Hidden Markov Model trained on historical S&P 500 stock data to discover hidden market regimes from observations without using hidden-state labels.

- Dataset: S&P 500 historical stock data.
- 470 stock sequences.
- 5 discrete observation symbols.
- 3 hidden states.
- Main topics: Forward-Backward algorithms, Gamma, Xi, Baum–Welch parameter estimation, convergence analysis, initialization comparison, and Viterbi decoding.

---

## Repository Structure

```text
Stochastic-Processes-Projects-Fall-2026/
│
├── README.md
├── requirements.txt
├── Stochastic_Processes_Projects_Fall_2026.pdf
│
├── project-1-markov-application/
│   ├── Report_Stochastic_Part_1.pdf
│   └── Project/
│       ├── weather.csv
│       ├── Mapping.ipynb
│       ├── mapped.csv
│       └── Markov_Chain_Analysis.ipynb
│
└── project-2-baum-welch/
    │
    ├── Report_Stochastic_Part_2.pdf
    │
    ├── Raw/
    │   ├── all_stocks_5yr.csv
    │   ├── getSandP.py
    │   └── merge.sh
    │
    ├── Processed/
    │   ├── data/
    │   │   └── processed_kaggle/
    │   │       ├── train_sequences.npy
    │   │       ├── test_sequences.npy
    │   │       ├── market_sequences.npy
    │   │       └── metadata.json
    │   │
    │   └── Project2_Code/
    │       ├── prepare_allstocks.py
    │       ├── hmm_core.py
    │       ├── baum_welch.py
    │       ├── run_part2.py
    │       ├── train_real_data.py
    │       ├── trained_model.npz
    │       ├── evaluate_model.py
    │       ├── convergence_inits.py
    │       ├── viterbi_eval.py
    │       ├── test_hmm_core.py
    │       └── test_baum_welch.py
    │
    └── results/
        ├── convergence_plot.png
        ├── init_comparison.json
        └── viterbi_stock_213.png
```

---

## Requirements and Setup

**Python 3.10+** is recommended.

Clone the repository:

```bash
git clone https://github.com/Mido-mashakl/Stochastic-Processes-Projects-Fall-2026.git

cd Stochastic-Processes-Projects-Fall-2026
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

# Project 1 — Markov Chain Application

## Seattle Weather Analysis

### Dataset

The project uses historical daily weather data containing weather observations for Seattle and another location.

The original dataset is stored in:

`project-1-markov-application/Project/weather.csv`

### Implementation

The project consists of two Jupyter notebooks:

**1. Mapping.ipynb**

- Loads and preprocesses the original weather dataset.
- Maps daily weather observations into three discrete states.
- Generates `mapped.csv` containing 1,461 daily Seattle observations.

**2. Markov_Chain_Analysis.ipynb**

Performs the Markov Chain analysis, including:

- Defining the state space.
- Constructing the transition probability matrix (P).
- Visualizing the state-transition diagram.
- Computing n-step transition probabilities for n = 2, n = 3, and a large n.
- Calculating and interpreting the steady-state distribution.
- Performing absorption analysis using N, B, and t.

### Running Project 1

Navigate to the project folder:

```bash
cd project-1-markov-application/Project
```

Optionally, regenerate the mapped dataset:

```bash
jupyter nbconvert --to notebook --execute --inplace Mapping.ipynb
```

Execute the Markov Chain analysis:

```bash
jupyter nbconvert --to notebook --execute --inplace Markov_Chain_Analysis.ipynb
```

Alternatively, open the notebooks in Jupyter Notebook or VS Code and select **Run All**.

The generated `mapped.csv` is already included in the repository, so rebuilding it is optional.

---

# Project 2 — Learning HMM Parameters with Baum–Welch

## 1. Dataset and Preprocessing (R1)

The project uses the public Kaggle dataset:

**S&P 500 Stock Data (All Stocks 5 Years)** by `camnugent`.

The original CSV file is stored in:

`project-2-baum-welch/Raw/all_stocks_5yr.csv`

### Preprocessing Pipeline

The preprocessing pipeline includes:

1. Loading and cleaning historical stock data.
2. Extracting closing prices for each stock.
3. Calculating daily log returns:

\[
r*t=\ln\left(\frac{Close_t}{Close*{t-1}}\right)
\]

4. Discretizing continuous log returns into five quantile-based observation symbols.
5. Splitting the sequences into training and testing datasets.

### Observation Symbols

| Symbol | Meaning  |
| ------ | -------- |
| 0      | Big Down |
| 1      | Down     |
| 2      | Flat     |
| 3      | Up       |
| 4      | Big Up   |

### Dataset Dimensions

| Dataset             | Shape      |
| ------------------- | ---------- |
| Training            | 470 × 1006 |
| Testing             | 470 × 252  |
| Observation symbols | 5          |

A total of 470 stock sequences were retained, while 35 stocks were excluded during preprocessing.

The hidden states are not provided as training labels. The model learns them entirely from the observation sequences.

To regenerate the processed data:

```bash
python prepare_allstocks.py
```

## 2. Model Design (R2)

We implemented a discrete Hidden Markov Model with:

| Parameter                          | Value |
| ---------------------------------- | ----: |
| Hidden states (N)                  |     3 |
| Observation symbols (M)            |     5 |
| Training sequences                 |   470 |
| Training observations per sequence |  1006 |

The three hidden states are expected to represent different market regimes:

- **Neutral:** Relatively stable market behavior.
- **Bearish:** Negative market movements.
- **Bullish:** Positive market movements.

These interpretations are determined after training by examining the learned emission probabilities.

## 3. Initialization (R3)

The HMM is defined using three parameters:

- **P:** Transition probability matrix (N × N).
- **E:** Emission probability matrix (N × M).
- **π:** Initial state probability vector (N).

The main model uses a reproducible initialization with random seed 42.

All initialized probability distributions are normalized:

- Every row of P sums to 1.
- Every row of E sums to 1.
- The elements of π sum to 1.

The initial parameter values are generated using `hmm_core.py` and are stored in `init_comparison.json` for the initialization experiments.

## 4. Baum–Welch Implementation (R4)

The Baum–Welch algorithm was implemented from scratch using Python and NumPy.

The implementation is divided into the following components:

| Component     | Description                                                                |
| ------------- | -------------------------------------------------------------------------- |
| Forward       | Computes forward probabilities using scaling.                              |
| Backward      | Computes backward probabilities using scaling.                             |
| Gamma         | Estimates the probability of being in each hidden state at each time step. |
| Xi            | Estimates transition probabilities between consecutive hidden states.      |
| Re-estimation | Updates P, E, and π using Gamma and Xi.                                    |
| Baum–Welch    | Repeats the E-step and M-step until convergence.                           |

### Implementation Files

- `hmm_core.py`: Initialization, scaled Forward and Backward algorithms, and likelihood calculations.
- `baum_welch.py`: Gamma, Xi, parameter re-estimation, and the Baum–Welch training loop.

### Validation Against hmmlearn

The implementation was validated against the `hmmlearn` library using the same synthetic dataset and model configuration.

| Configuration             | Value |
| ------------------------- | ----: |
| Sequences                 |    50 |
| Observations per sequence |   300 |
| Hidden states             |     3 |
| Observation symbols       |     5 |
| EM iterations             |    10 |

Comparison results:

| Parameter | Maximum Absolute Difference |
| --------- | --------------------------: |
| P         |                7.88 × 10⁻¹⁵ |
| E         |                3.39 × 10⁻¹⁵ |
| π         |                3.66 × 10⁻¹⁵ |

Both implementations produced the same log-likelihood:

```text
Our implementation: -22795.251497
hmmlearn:            -22795.251497

Result: MATCH
```

The differences are within floating-point numerical precision.

The `hmmlearn` library was used only for validation, not for training the final model.

## 5. Convergence Analysis (R5)

The algorithm iteratively updates the HMM parameters until the improvement in total training log-likelihood becomes sufficiently small.

### Stopping Criterion

The stopping rule is:

\[
|LL*t-LL*{t-1}| < 10^{-8}\times D
\]

Where D is the total number of training observations.

\[
D=470\times1006=472820
\]

Therefore:

\[
tol=0.0047282
\]

A maximum of 5,000 iterations was allowed.

### Convergence Results

| Initialization | Iterations | Training LL / Observation | Testing LL / Observation | Status    |
| -------------- | ---------: | ------------------------: | -----------------------: | --------- |
| Team Seed 42   |       1376 |                 -1.482997 |                -1.422655 | Converged |
| Near Uniform   |        602 |                 -1.480276 |                -1.416054 | Converged |
| Random Seed 1  |       2845 |                 -1.483231 |                -1.423096 | Converged |

All three experiments reached the convergence tolerance before the maximum iteration limit.

### Convergence Visualization

The log-likelihood was recorded at every iteration and plotted to demonstrate the learning process.

![Baum-Welch Convergence Plot](results/convergence_plot.png)

**Figure 1.** Average log-likelihood per observation versus iteration for the three initialization strategies.

## 6. Final Model and Hidden State Interpretation (R6)

The final model was obtained using the Team Seed 42 initialization.

The trained parameters are stored in:

`trained_model.npz`

### Final Parameters

**Transition Matrix (P):**

\[
P=
\begin{bmatrix}
0.9824 & 0.0176 & 0.0000\\
0.0000 & 0.5553 & 0.4447\\
0.0717 & 0.5453 & 0.3830
\end{bmatrix}
\]

**Emission Matrix (E):**

\[
E=
\begin{bmatrix}
0.0466 & 0.2648 & 0.3705 & 0.2685 & 0.0495\\
0.3293 & 0.3862 & 0.2839 & 0.0005 & 0.0000\\
0.0000 & 0.0000 & 0.0334 & 0.5208 & 0.4458
\end{bmatrix}
\]

**Initial State Probabilities (π):**

\[
\pi=[0.7440,\;0.2254,\;0.0306]
\]

### Hidden State Interpretation

The learned emission probabilities suggest the following interpretations:

| Hidden State | Most Likely Observations | Interpretation |
| ------------ | ------------------------ | -------------- |
| State 0      | Flat, Up                 | Neutral        |
| State 1      | Down, Big Down           | Bearish        |
| State 2      | Up, Big Up               | Bullish        |

Additional analysis showed the following steady-state distribution:

\[
[0.6310,\;0.2145,\;0.1546]
\]

The expected duration of consecutive days in each state is:

| Hidden State | Expected Duration |
| ------------ | ----------------: |
| Neutral      |        56.94 days |
| Bearish      |         2.25 days |
| Bullish      |         1.62 days |

These results indicate that the Neutral state has a considerably higher persistence probability than the other states.

## 7. Different Initializations (R7)

To investigate the effect of initial parameters on the Baum–Welch algorithm, three different initialization strategies were tested:

1. **Team Seed 42:** The initialization used for the final team model.
2. **Near Uniform:** Nearly uniform probability distributions with small random variations.
3. **Random Seed 1:** Random probability distributions generated using the Dirichlet distribution.

All experiments used the same training dataset, model dimensions, and stopping criterion.

### Performance Comparison

| Initialization | Training LL / Observation | Testing LL / Observation |
| -------------- | ------------------------: | -----------------------: |
| Team Seed 42   |                 -1.482997 |                -1.422655 |
| Near Uniform   |                 -1.480276 |                -1.416054 |
| Random Seed 1  |                 -1.483231 |                -1.423096 |

The Near Uniform initialization achieved the highest training and testing log-likelihood values among the three experiments.

### Parameter Comparison

After aligning the hidden-state labels to account for label switching, the maximum absolute differences compared with the Team Seed 42 model were:

| Initialization | P Difference | E Difference | π Difference |
| -------------- | -----------: | -----------: | -----------: |
| Near Uniform   |       0.6009 |       0.3415 |       0.2553 |
| Random Seed 1  |       0.0717 |       0.3319 |       0.5239 |

The results show that different initializations can lead to different learned parameter values, even when all runs converge.

This behavior is consistent with Baum–Welch potentially converging to different local maxima of the likelihood function.

### Initialization Comparison Visualization

The convergence plot also illustrates the differences in the learning trajectories of the three initialization strategies.

The complete numerical results, including initial parameters, final parameters, iteration histories, and likelihood values, are stored in:

`results/init_comparison.json`

## 8. Using the Learned Model (R8)

The trained HMM was used to decode hidden-state sequences and evaluate unseen observations.

### Viterbi Decoding

The Viterbi algorithm was applied to test stock #213, which contains 252 trading-day observations.

The results were:

| Metric                                                 |   Value |
| ------------------------------------------------------ | ------: |
| Forward log-likelihood, log P(O)                       | -396.18 |
| Viterbi best-path log probability, log P(O, best path) | -405.83 |

The number of days assigned to each hidden state was:

| Hidden State      | Number of Days |
| ----------------- | -------------: |
| State 0 (Neutral) |             77 |
| State 1 (Bearish) |             97 |
| State 2 (Bullish) |             78 |

### Viterbi Visualization

![Viterbi Decoding](results/viterbi_stock_213.png)

**Figure 2.** Observed stock movements and their corresponding Viterbi-decoded hidden states.

### Test Dataset Evaluation

The model was also evaluated on all 470 test sequences.

The average log-likelihood per observation was:

\[
LL\_{test}=-1.422655
\]

The uniform baseline was:

\[
LL\_{baseline}=-\ln(5)=-1.6094
\]

Since the learned model achieved a higher log-likelihood than the uniform baseline, it assigns better probabilities to the unseen observations.

The Forward log-likelihood was also verified against `hmm_core.log_likelihood`.

---

## Running Project 2

All commands below must be executed from the `Project2_Code` directory.

Navigate to:

```bash
cd project-2-baum-welch/Processed/Project2_Code
```

### Execution Steps

| Step         | Command                       | Description                                                             | Approx. Time    |
| ------------ | ----------------------------- | ----------------------------------------------------------------------- | --------------- |
| 0 (Optional) | `python prepare_allstocks.py` | Rebuilds the processed dataset                                          | 10 sec          |
| 1            | `python test_hmm_core.py`     | Tests Forward, Backward, scaling, and lecture examples                  | 10 sec          |
| 2            | `python test_baum_welch.py`   | Tests Gamma, Xi, re-estimation, and EM monotonicity                     | Less than 1 sec |
| 3            | `python run_part2.py`         | Runs the lecture example and initial likelihood calculations            | 5 sec           |
| 4 (Optional) | `python train_real_data.py`   | Trains the final model and overwrites `trained_model.npz`               | 5 min           |
| 5            | `python evaluate_model.py`    | Evaluates training and testing likelihoods                              | 5 sec           |
| 6            | `python viterbi_eval.py`      | Interprets hidden states and performs Viterbi decoding                  | 15 sec          |
| 7            | `python convergence_inits.py` | Runs three initialization experiments and generates convergence results | 17 min          |

_Execution times are approximate and depend on hardware._

**Important:** The final trained model is already included in the repository as `trained_model.npz`. Therefore, retraining is optional. Steps 5 and 6 can run directly after cloning and installing dependencies.

---

**Alexandria University — Faculty of Computer and Data Science**

**Stochastic Processes | Fall 2026**
