# Stochastic Processes Projects — Fall 2026

Two separate course projects for **Stochastic Processes** (Alexandria University, FCDS):

1. **Project 1 — Markov Chain application:** Seattle daily weather modelled as a 3-state Markov chain (Sunny / Cloudy / Rainy).
2. **Project 2 — Learning HMM parameters with Baum–Welch:** hidden market regimes learned from S&P 500 daily returns (470 stocks, 5 return symbols, 3 hidden states).

Each project has its own code, data and report (`Report_Stochastic_Part_1.pdf`, `Report_Stochastic_Part_2.pdf`).
Every number and figure in the reports can be regenerated from the code below.

---

## Repository Structure

```text
Stochastic-Processes-Projects-Fall-2026/
├── README.md
├── requirements.txt
├── Stochastic_Processes_Projects_Fall_2026.pdf      # course handout
│
├── project-1-markov-application/
│   ├── Report_Stochastic_Part_1.pdf
│   └── Project/
│       ├── weather.csv                    # raw data (Seattle + other location)
│       ├── Mapping.ipynb                  # weather.csv -> mapped.csv (3 states)
│       ├── mapped.csv                     # Seattle, 1,461 days, one state per day
│       └── Markov_Chain_Analysis.ipynb    # R1–R5: P, diagram, Pⁿ, steady state, absorption
│
└── project-2-baum-welch/
    ├── Report_Stochastic_Part_2.pdf
    ├── REPORT_UPDATES.md                  # numbers that changed after running every model to convergence
    ├── Raw/
    │   ├── all_stocks_5yr.csv             # Kaggle "S&P 500 stock data" (camnugent)
    │   └── getSandP.py, merge.sh          # original collection scripts (IEX API, no longer online - provenance only)
    ├── Processed/
    │   ├── data/processed_kaggle/         # train/test/market sequences + metadata.json
    │   └── Project2_Code/
    │       ├── prepare_allstocks.py       # R1  raw CSV -> symbol sequences
    │       ├── hmm_core.py                # R3/R4 init, scaled forward/backward, log-likelihood
    │       ├── baum_welch.py              # R4  gamma, xi, re-estimation, EM loop
    │       ├── run_part2.py               # R3/R4 demo: lecture example + initial log-likelihoods
    │       ├── train_real_data.py         # R5/R6 trains the final model -> trained_model.npz
    │       ├── trained_model.npz          # final model (team_seed42), committed so nothing must be retrained
    │       ├── evaluate_model.py          # train vs test log-likelihood
    │       ├── convergence_inits.py       # R5/R7 three initializations + convergence plot
    │       ├── viterbi_eval.py            # R6/R8 interpretation, Viterbi, held-out likelihood
    │       ├── compare_hmmlearn.py        # R4  cross-check against hmmlearn (comparison only)
    │       ├── test_hmm_core.py           # tests for hmm_core.py
    │       └── test_baum_welch.py         # tests for baum_welch.py
    └── results/
        ├── convergence_plot.png
        ├── init_comparison.json
        └── viterbi_stock_213.png
```

---

## Setup

Python 3.10+ is recommended.

```bash
git clone https://github.com/Mido-mashakl/Stochastic-Processes-Projects-Fall-2026.git
cd Stochastic-Processes-Projects-Fall-2026
pip install -r requirements.txt
```

---

## Running Project 1

```bash
cd project-1-markov-application/Project
jupyter nbconvert --to notebook --execute --inplace Mapping.ipynb               # optional: rebuilds mapped.csv
jupyter nbconvert --to notebook --execute --inplace Markov_Chain_Analysis.ipynb
```

Or open both notebooks in Jupyter / VS Code and *Run All*. `mapped.csv` is already committed, so `Mapping.ipynb` is only needed to rebuild it.

---

## Running Project 2

All scripts are run **from the `Project2_Code` folder** (they import each other and find the data/results folders relative to their own location).

```bash
cd project-2-baum-welch/Processed/Project2_Code
```

| Step | Command | What it does | Time* |
|---|---|---|---|
| 0 (optional) | `python prepare_allstocks.py` | Rebuilds `data/processed_kaggle/` from `Raw/all_stocks_5yr.csv` (output is identical to the committed files) | ~10 s |
| 1 | `python test_hmm_core.py` | Tests forward/backward, scaling, lecture example | ~10 s |
| 2 | `python test_baum_welch.py` | Tests gamma, xi, re-estimation, EM monotonicity | < 1 s |
| 3 | `python run_part2.py` | Lecture example + initial log-likelihoods (R3/R4 tables) | ~5 s |
| 4 (optional) | `python train_real_data.py` | Trains the final model to convergence and **overwrites `trained_model.npz`** | ~5 min |
| 5 | `python evaluate_model.py` | Train / test log-likelihood of `trained_model.npz` | ~5 s |
| 6 | `python viterbi_eval.py` | R6 interpretation + R8 Viterbi on test stock #213 → `results/viterbi_stock_213.png` | ~15 s |
| 7 | `python convergence_inits.py` | R5/R7: three initializations to convergence → `results/convergence_plot.png`, `results/init_comparison.json` | ~17 min |
| 8 (optional) | `python compare_hmmlearn.py` | Checks our Baum-Welch equals hmmlearn to machine precision | ~5 s |

\* measured on a single CPU core.

`trained_model.npz` is committed, so steps 5 and 6 work straight after cloning. Step 4 is only needed to reproduce it (it gives the identical file).

### Stopping rule (R5)

Baum-Welch stops when the gain in **total** training log-likelihood is below `1e-8 × number of observations`
(≈ 4.73 × 10⁻³ for 470 × 1006 observations), with a safety cap of 5,000 iterations.
Every run reaches the tolerance before the cap:

| Initialization | Iterations | Train LL / obs | Test LL / obs | Stop reason |
|---|---|---|---|---|
| team_seed42 (final model) | 1376 | −1.482997 | −1.422655 | tolerance reached |
| near_uniform | 602 | −1.480276 | −1.416054 | tolerance reached |
| random_seed1 | 2845 | −1.483231 | −1.423096 | tolerance reached |

Uniform baseline: ln(1/5) = −1.6094.

---

## Submission Checklist

### Project 1
- [x] Problem, states, and Markov-property justification are documented.
- [x] Transition matrix `P` and state-transition diagram are included.
- [x] Every row of `P` sums to `1`.
- [x] n-step results include `n = 2`, `n = 3`, and a large `n`.
- [x] Steady-state analysis and interpretation are included.
- [x] Absorption analysis includes `N`, `B`, and `t`.

### Project 2
- [x] Dataset source, size, and preprocessing are documented.
- [x] Continuous observations are discretized (5 quantile-based symbols).
- [x] Number and expected meaning of hidden states are justified.
- [x] Initial `P`, `E`, and `π` are provided and normalized.
- [x] Forward, Backward, gamma, xi, and re-estimation are implemented from scratch.
- [x] Convergence criterion and log-likelihood plot are included; all runs converge.
- [x] Three initializations are compared.
- [x] Viterbi decoding and new-sequence likelihood are demonstrated.
- [x] `hmmlearn` is used only for comparison (`compare_hmmlearn.py`).

---

## Team

| # | Name | University ID |
|---|---|---|
| 01 | Mohamed Magdy | 2401249149 |
| 02 | Amir Mohamed | 2401247889 |
| 03 | Mohamed Mahdy | 2401244101 |
| 04 | Abdelrahman Mohamed | 2401241678 |
| 05 | Rowan Hussein | 2401248430 |
| 06 | Doaa Abdelsattar | 2401248020 |
| 07 | Ziad Mohamed Sabry | 2401242765 |
| 08 | Ahmed Mostafa Ahmed | 2401241414 |

## References

- Course handout: *Stochastic Processes — Course Projects, Fall 2026* (`Stochastic_Processes_Projects_Fall_2026.pdf`).
- L. R. Rabiner (1989), *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*, Proc. IEEE 77(2).
- Dataset: Kaggle, *S&P 500 stock data* (`all_stocks_5yr.csv`), user camnugent.
