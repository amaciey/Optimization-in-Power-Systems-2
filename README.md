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
