# Stochastic Processes Projects — Fall 2026

Two separate course projects for **Stochastic Processes**:

1. **Project 1 — Application of a Markov Model or a Hidden Markov Model**
2. **Project 2 — Learning HMM Parameters with the Baum–Welch Algorithm**

> **Course deadline:** Saturday, 5 December 2026  
> **Implementation:** Python  
> **Team distribution:** 8 contributors — 4 for Project 1 and 4 for Project 2.

## Repository Overview

This repository contains the source code, datasets, experiments, visualizations, and reports for both course projects. The projects must remain **separate**: each project has its own implementation and written report.

---

# Project 1 — Application of a Markov Model or a Hidden Markov Model

Choose a real-life problem and model it as either a **Markov Chain** or a **Hidden Markov Model (HMM)**. Define the states (and observations, if using an HMM), construct the model matrices, and analyze the system.

## Requirements

- **R1 — Problem and Model:** Describe the problem, define states and (for an HMM) observations, and explain why the Markov property is reasonable.
- **R2 — Transition Matrix:** Build `P` from data or justified assumptions, draw the state-transition diagram, and verify every row sums to `1`.
- **R3 — n-step Behavior:** Given initial distribution `π`, calculate `π · Pⁿ`; include at least `n = 2`, `n = 3`, and one large `n`, plus selected n-step transition probabilities.
- **R4 — Steady State:** Solve `π = π · P`, with `Σπᵢ = 1`; interpret long-run proportions and confirm using a large `Pⁿ`. If there are absorbing states, explain the limit of `Pⁿ` instead.
- **R5 — Absorption Analysis:** Put `P` in canonical form; calculate `N = (I − Q)⁻¹`, `B = N · R`, and `t = N · 1`; interpret the results. If there is no natural absorbing state, make a target state absorbing and analyze the expected time to reach it.

### Additional requirements if Project 1 uses an HMM

- **R6 — HMM Parameters:** Define hidden states, observation symbols, and `P`, `E`, and `π`. Apply R2–R5 to the hidden-state chain.
- **R7 — Evaluation:** Implement Forward and calculate the probability of at least one observation sequence.
- **R8 — Decoding:** Implement Viterbi to find the most likely hidden-state sequence for at least one observation sequence.

> If a regular Markov Chain is selected, the general requirements R1–R5 apply. R6–R8 apply only if Project 1 is modeled as an HMM.

## Project 1 — Team Tasks (4 Contributors)

| Contributor | Responsibility | Tasks |
|---|---|---|
| **Person 1 — Problem & Model** | R1 | Select and describe the problem; define states and observations (if applicable); explain the Markov property; identify a suitable data source or justify assumptions. |
| **Person 2 — Transition Matrix** | R2 | Build `P`; calculate transition probabilities; draw the state-transition diagram; verify every row sums to `1`. |
| **Person 3 — n-step Behavior & Steady State** | R3–R4 | Define `π`; calculate `π · P²`, `π · P³`, and a large-n result; calculate selected n-step probabilities; solve and interpret steady state; verify using a large power of `P`. |
| **Person 4 — Absorption & Integration** | R5 + integration | Convert the matrix to canonical form; identify `Q` and `R`; calculate `N`, `B`, and `t`; interpret absorption; integrate and test the code; help prepare the report. |

---

# Project 2 — Learning HMM Parameters with Baum–Welch

Use a training dataset containing **observation sequences only**, with no hidden-state labels during training. Implement **Baum–Welch** to estimate `P`, `E`, and `π` from the observations.

## Requirements

- **R1 — Dataset:** Use a real or public dataset of observation sequences. Describe its source, size, and preprocessing. Convert continuous data into finite observation symbols when needed (e.g. `Low`, `Medium`, `High`).
- **R2 — Model Design:** Choose the number of hidden states `N`, justify the choice, and state what each hidden state is expected to represent.
- **R3 — Initialization:** Provide initial `P`, `E`, and `π`; every row of `P` and `E` must sum to `1`, and `π` must sum to `1`.
- **R4 — Algorithm:** Implement Forward, Backward, gamma (`γ`), xi (`ξ`), and the re-estimation formulas for `P`, `E`, and `π` yourselves in Python. Libraries such as `hmmlearn` may be used only to compare results.
- **R5 — Convergence:** Iterate until convergence, report the stopping criterion, and plot log-likelihood against iteration number.
- **R6 — Results:** Present final `P`, `E`, and `π`, and interpret the learned hidden states.
- **R7 — Initial Values:** Run from at least two different initializations, compare results, and explain differences. Baum–Welch may reach a local maximum.
- **R8 — Using the Model:** Decode at least one sequence with Viterbi, or calculate the likelihood of a new sequence.

> If a dataset includes true hidden labels, remove them during training. Labels may be used only afterwards to evaluate the learned model.

## Project 2 — Team Tasks (4 Contributors)

### Person 1 — Dataset & Model Design
**Requirements: R1 + R2**

- Select a real or public dataset.
- Describe the dataset source, size, and preprocessing.
- Convert the data into observation symbols.
- Choose the number of hidden states and explain what each hidden state is expected to represent.
- Prepare the dataset in a suitable format for training.

### Person 2 — Initialization & Forward/Backward Algorithms
**Requirements: R3 + Part of R4**

- Define the initial values of `P`, `E`, and `π`.
- Ensure that each row sums to `1`.
- Implement the Forward Algorithm.
- Implement the Backward Algorithm.
- Calculate the Log-Likelihood.

### Person 3 — Baum-Welch Algorithm
**Requirements: Remaining Part of R4**

- Calculate Gamma (`γ`).
- Calculate Xi (`ξ`).
- Implement the re-estimation formulas.
- Update `P`, `E`, and `π`.
- Combine all steps into a complete Baum–Welch algorithm.

### Person 4 — Convergence & Evaluation
**Requirements: R5–R8**

- Run the algorithm until convergence.
- Plot Log-Likelihood vs. Iterations.
- Present and interpret the final `P`, `E`, and `π`.
- Run the algorithm using at least two different initializations.
- Compare the results and explain the differences.
- Use the Viterbi algorithm to decode at least one sequence or calculate the likelihood of a new sequence.

---

## Shared Team Responsibilities

- Every contributor should understand the overall project, not only their assigned task.
- Each contributor should document their methods, formulas, code, and results.
- Review calculations and code across contributors before merging.
- Keep the two projects' code, data, and reports separate.
- Ensure every number and plot in the reports is reproducible from the submitted code.
- Include all team members' names and university IDs in each project's report.

## Suggested Repository Structure

```text
Stochastic-Processes-Projects-Fall-2026/
│
├── README.md
│
├── project-1-markov-application/
│   ├── data/
│   ├── notebooks/
│   ├── src/
│   ├── results/
│   └── report/
│
└── project-2-baum-welch/
    ├── data/
    ├── notebooks/
    ├── src/
    ├── results/
    └── report/
```

## Commands to Create the Folder Structure

### Windows PowerShell

Run from the directory where you want to create the repository:

```powershell
mkdir Stochastic-Processes-Projects-Fall-2026
cd Stochastic-Processes-Projects-Fall-2026

mkdir project-1-markov-application
mkdir project-1-markov-application\data
mkdir project-1-markov-application\notebooks
mkdir project-1-markov-application\src
mkdir project-1-markov-application\results
mkdir project-1-markov-application\report

mkdir project-2-baum-welch
mkdir project-2-baum-welch\data
mkdir project-2-baum-welch\notebooks
mkdir project-2-baum-welch\src
mkdir project-2-baum-welch\results
mkdir project-2-baum-welch\report

New-Item README.md -ItemType File
```

### macOS / Linux / Git Bash

```bash
mkdir -p Stochastic-Processes-Projects-Fall-2026
cd Stochastic-Processes-Projects-Fall-2026

mkdir -p project-1-markov-application/{data,notebooks,src,results,report}
mkdir -p project-2-baum-welch/{data,notebooks,src,results,report}

touch README.md
```

### Git Commands to Initialize and Push

Create an empty GitHub repository first, then run inside the project folder. Replace the URL with your own:

```bash
git init
git add .
git commit -m "Initial project structure and README"
git branch -M main
git remote add origin https://github.com/USERNAME/REPOSITORY-NAME.git
git push -u origin main
```

## Suggested Timeline

| Date | Milestone |
|---|---|
| 26–27 November 2026 | Confirm project ideas and prepare datasets |
| 28–29 November | Build models and implement core calculations |
| 30 November – 1 December | Complete algorithms and analysis |
| 2 December | Test results and fix issues |
| 3 December | Prepare both reports and figures |
| 4 December | Final review and presentation preparation |
| **5 December** | **Submission deadline** |

## Final Submission Checklist

### Project 1
- [ ] Problem, states, and Markov-property justification are documented.
- [ ] Transition matrix `P` and state-transition diagram are included.
- [ ] Every row of `P` sums to `1`.
- [ ] n-step results include `n = 2`, `n = 3`, and a large `n`.
- [ ] Steady-state analysis and interpretation are included.
- [ ] Absorption analysis includes `N`, `B`, and `t`.
- [ ] If using an HMM, additional requirements R6–R8 are completed.

### Project 2
- [ ] Dataset source, size, and preprocessing are documented.
- [ ] Continuous observations are discretized when necessary.
- [ ] Number and expected meaning of hidden states are justified.
- [ ] Initial `P`, `E`, and `π` are provided and normalized.
- [ ] Forward, Backward, gamma, xi, and re-estimation are implemented from scratch.
- [ ] Convergence criterion and log-likelihood plot are included.
- [ ] At least two initializations are compared.
- [ ] Viterbi decoding or new-sequence likelihood is demonstrated.
- [ ] `hmmlearn` is used only for comparison, if used.

## Reference

Course handout: **Stochastic Processes — Course Projects, Fall 2026**.
