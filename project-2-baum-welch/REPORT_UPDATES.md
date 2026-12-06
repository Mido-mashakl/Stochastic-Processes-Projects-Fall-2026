# Report Updates — Project 2 (after running every model to convergence)

In the submitted report, `team_seed42` and `random_seed1` stopped at the 1,000-iteration cap without meeting the
stopping rule. The cap is now 5,000 and every run stops on the tolerance
(gain in total log-likelihood < 1e-8 × 473,820 ≈ 4.73 × 10⁻³).
`train_real_data.py` now uses the same rule, so `trained_model.npz` equals the converged `team_seed42` run.

**The structure and interpretation of every model is unchanged** (calm / bearish / bullish for team_seed42,
persistent volatility regimes for near_uniform). Only the numbers below change. Sections not listed (R1–R4) are unchanged.

---

## R5 — Convergence table and text

| Initialization | Iterations | Train LL / obs | Test LL / obs | Stop reason |
|---|---|---|---|---|
| team_seed42 | **1376** (was 1000) | **−1.482997** (was −1.483004) | **−1.422655** (was −1.422648) | **tolerance reached** (was max_iter) |
| near_uniform | 602 | −1.480276 | −1.416054 | tolerance reached |
| random_seed1 | **2845** (was 1000) | **−1.483231** (was −1.483350) | **−1.423096** (was −1.423108) | **tolerance reached** (was max_iter) |

Text changes:
- "…falls below 10⁻⁸ per observation … or after **5,000** iterations" (was 1,000).
- Plateau: team_seed42 leaves it at about iteration 234, near_uniform at about 220, random_seed1 at about 347 (unchanged in substance).
- "No overfitting" bullet: test LL range −1.416 to −1.423, train −1.480 to −1.483 (unchanged).
- Replace the figure with the new `results/convergence_plot.png` (x-axis now runs to ~2,850).

## R6 — Final parameters of team_seed42

| P | S0 | S1 | S2 |
|---|---|---|---|
| S0 | 0.9824 | 0.0176 | 0.0000 |
| S1 | 0.0000 | **0.5553** | **0.4447** |
| S2 | **0.0717** | **0.5453** | **0.3830** |

| E | Big Dn | Down | Flat | Up | Big Up |
|---|---|---|---|---|---|
| S0 | 0.0466 | 0.2648 | 0.3705 | **0.2685** | 0.0495 |
| S1 | **0.3293** | **0.3862** | **0.2839** | **0.0005** | **0.0000** |
| S2 | **0.0000** | **0.0000** | **0.0334** | **0.5208** | **0.4458** |

π = (**0.7440**, **0.2254**, **0.0306**)

Text changes:
- State 1 (bearish): emissions **0.33, 0.39, 0.28** on Big Down, Down, Flat.
- State 2 (bullish): Up and Big Up **0.52, 0.45**.
- States 1 and 2: from State 1 to State 2 with **0.44**; from State 2 back to State 1 with **0.55** (and to State 0 with **0.07**).
  Expected durations **2.2 days** (State 1) and **1.6 days** (State 2); State 0 about **57 days** (unchanged).
- π = (0.744, 0.225, 0.031). Long-run distribution ≈ (**0.63, 0.21, 0.15**).
- Redraw the state diagram with the new P.

## R7 — Other two runs and comparison

near_uniform: **unchanged** (it already converged).

random_seed1 (new final values):

| P | S0 | S1 | S2 |
|---|---|---|---|
| S0 | 0.4984 | 0.0279 | 0.4737 |
| S1 | 0.0000 | 0.9732 | 0.0268 |
| S2 | 0.5915 | 0.0000 | 0.4085 |

| E | BDn | Dn | Flat | Up | BUp |
|---|---|---|---|---|---|
| S0 | 0.0894 | 0.4872 | 0.4064 | 0.0170 | 0.0000 |
| S1 | 0.1920 | 0.2254 | 0.1815 | 0.2159 | 0.1852 |
| S2 | 0.0000 | 0.0000 | 0.3192 | 0.5669 | 0.1139 |

π = (0.6441, 0.2201, 0.1358)

Max |difference| vs team_seed42 after label matching:

| Initialization | max \|ΔP\| | max \|ΔE\| | max \|Δπ\| |
|---|---|---|---|
| team_seed42 | 0.0000 | 0.0000 | 0.0000 |
| near_uniform | **0.6009** | **0.3415** | **0.2553** |
| random_seed1 | **0.0717** | **0.3319** | **0.5239** |

Text changes:
- Log-likelihoods now differ by only about **0.003** per observation (unchanged conclusion: flat surface, several local optima).
- **Remove** the "Speed" bullet's claim that only near_uniform met the tolerance and that the cap may explain the deficit.
  New wording: *"All three runs met the tolerance (602, 1376 and 2845 iterations). near_uniform left the plateau
  first and converged fastest; random_seed1 needed the most iterations. Since all runs truly converged, the
  likelihood differences come from different local optima, not from stopping early."*

## R8 — Viterbi (test stock #213)

| Quantity | Value |
|---|---|
| log P(O) of stock #213 | **−396.18** (was −396.19) |
| log P(O, best path) | **−405.83** (was −407.72) |
| Days in State 0 / 1 / 2 | 77 / 97 / 78 (unchanged) |
| First 30 decoded states | all State 0 (unchanged) |
| Test set average LL per obs | **−1.4227** (was −1.4226) |

Text changes:
- Gap between forward and Viterbi = **9.65 nats** (was 11.53) → best path carries about **e^−9.65 ≈ 6 × 10⁻⁵**
  of the total probability (was ≈ 10⁻⁵).
- Forward LL −396.18 over 252 days ≈ −1.57 per day (unchanged).
- Replace the figure with the new `results/viterbi_stock_213.png`.

## Conclusion / Verification table

- "Tolerance: only near_uniform met the tolerance…" → **"All three runs met the tolerance (602, 1376 and 2845 iterations)."**
- Verification row "Viterbi vs. forward": **−405.83 ≤ −396.18**.
- Optionally add a row: *hmmlearn cross-check — same parameters and log-likelihood after 10 EM iterations — max difference 8 × 10⁻¹⁵ — Verified ✓* (`compare_hmmlearn.py`).
