# Assignment 2 · Q3

This directory is self-contained. To add it to your branch, extract the ZIP
and add the `Q3_380/` directory at the repository root.

## Reproduce the archived Task 2 result

Use Python and an active Gurobi academic licence. Run these commands from
inside `Q3_380/`.

```bash
python -m pip install -r requirements.txt
python run_q3.py --replay-task2 --time-limit 120 --output results/replay
```

This fixes the 24 hourly prices from the `risk_neutral` column of
`data/q3_warm_prices.csv`. The model evaluates five equally weighted
training scenarios on day d1, generated with seed 1. It enforces
expected budget balance and expected individual rationality against
contract I. The archived feasible social cost is 379.998742 DKK/day,
or 380.00 DKK/day. The historical SCIP run reported a 370.130853 DKK/day
lower bound and a 2.60% gap. These historical figures refer to the free-price
search. The replay evaluates the saved tariff under Gurobi.

The replay writes scenario costs and manager balances to
`results/replay/task2_replay_scenarios.csv`. The two files beginning with
`SDP_task2_replay_` contain the hourly dispatch and solver summary.

## Run the full Q3 comparison

```bash
python run_q3.py --time-limit 30 --warm-start-seconds 45 --output results/full
```

The script trains a nominal tariff, a risk-neutral five-scenario tariff,
a mean–CVaR tariff and a chance-constrained tariff. It then evaluates all
available tariffs on the same 100 held-out scenarios generated with seed
20261123. Training uses the saved tariffs as starting candidates and can
return improved tariffs. Inspect `summary.json` for the training status
and gap and `test_summary.csv` for the sample comparison.

The CVaR confidence level is 80%, with a weight of 0.5. The chance variant
requires every hour of at least 80% of the training scenario mass to stay
within 1 kW of the import allowance. These experimental settings can be
changed via command-line flags. A time-limited incumbent is a feasible
solution and the reported gap describes the remaining uncertainty.
As in Assignment 1: keep data loading, model building, solving and plotting separate; document every function you add
(a short docstring with inputs, outputs and units); make each experiment of the report runnable with a single command
and save its outputs under `results/`; fix and report the seeds of every scenario set; and commit regularly with
meaningful messages - the git history is also a record of everyone's contribution. The graders should be able to open
the code, follow this README, and reproduce every number and figure of the report.

## 6. Question 2: dynamic pricing

The pricing problem DP is the formulation `"DP"` of `CommunityOptimizationModel` in `src/model.py`: the bilevel
problem reformulated as one MILP (the members' KKT conditions with big-M complementarity, the payments linearized by
strong duality), with switches for budget balance (`--bb`), individual rationality (`--ir`, benchmark I by default),
penalized slack (`--slack`) and per-member prices (`--disc`). Files added for Question 2:

| File | Content |
|---|---|
| `src/q2_analysis.py` | Section 2.3: DP against C (totals, prices against the duals of C, member schedules) and the indifferent member-hours |
| `src/q2_comparison.py` | Section 2.4: the table of the pricing variants and the gain of every member against I and R |
| `src/plotting.py` | `plot_q2_net_exchange`, `plot_q2_member_diff`, `plot_q2_lp_range`: Figures 6-8 |
| `src/q2_sensitivity.py` | Section 2.5: sensitivity on the cap and on alpha (feasibility of each step, cost above C, blocking members) |
| `data/q2_dp_solution_base_d1.csv` | The optimal solution of DP with the cap only reported in Section 2.3 (every variable: prices, schedules, duals, binaries) |

DP with the cap only has many optimal solutions with the same cost (prices in hours where no member can respond,
schedules of indifferent members), and they settle the members differently. `data/q2_dp_solution_base_d1.csv` is
given to Gurobi as MIP start, so that every run reports the solution of the report; Gurobi still proves its
optimality (gap 0).

Run from the repository root (Gurobi academic licence required, Section 1.2):

```bash
# Section 2.3: Table 7, Figures 6-8 and the indifferent member-hours  -> results/base/d1/DP_vs_C/
python -m src.q2_analysis

# Section 2.4: the five models of Table 8                              -> results/base/d1/<variant>/community/
python main.py --formulation C
python main.py --formulation DP                        # cap only
python main.py --formulation DP --bb                   # + budget balance
python main.py --formulation DP --bb --ir              # + individual rationality (against I)
python main.py --formulation DP --bb --ir --disc       # + per-member prices

# Table 8 and Figure 9 (reads the five runs above)                     -> results/base/d1/Q2_step4/
python -m src.q2_comparison

# Section 2.5: sensitivity on the cap and on alpha                      -> results/base/d1/Q2_sensitivity/
python -m src.q2_sensitivity --param cap                               # 0.5 ... 1.5 x the base cap, 60 s per MIP
python -m src.q2_sensitivity --param cap --values 2.0 3.0 5.0          # loose caps
python -m src.q2_sensitivity --param cap --values 0.65 0.8 0.9 2.0 --time-limit 300   # hardest values, 300 s
python -m src.q2_sensitivity --param alpha                             # alpha = 50 ... 0.25 DKK/kWh
```

| Output | In the report |
|---|---|
| `DP_vs_C/summary_C_vs_DP.csv` | totals of C and DP quoted in Section 2.3 |
| `DP_vs_C/prices_C_vs_DP.csv` | Table 7 |
| `DP_vs_C/net_exchange.png`, `member_diff.png` | Figures 6 and 7 |
| `DP_vs_C/lp_range.png`, `lp_range*.csv` | Figure 8 and the count of indifferent member-hours |
| `Q2_step4/community_table.csv` | Table 8 |
| `Q2_step4/member_gains.png` / `.pdf` | Figure 9 |
| `Q2_sensitivity/cap.csv`, `alpha.csv`, `cap.png`, `alpha.png` | Section 2.5 (one row per value and variant; `--plot-only` redraws a figure from its CSV) |

Solver settings: DP with the cap only is solved to proven optimality; the variants with budget balance or individual
rationality stop at a 0.1 % gap or after 60 s (`--time-limit`). Solve times, and the solution of a run that stops at
the time limit (DP + BB + IR), can differ slightly on another machine.
