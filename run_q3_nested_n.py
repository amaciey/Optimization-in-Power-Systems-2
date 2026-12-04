"""Nested training-set experiment for Q3.5 using the Q3 training and evaluation routines."""
from argparse import Namespace
from pathlib import Path
from time import perf_counter
import pandas as pd
import run_q3 as q

def train_nested(data, scenarios, args, seed):
    model = q.build_model(data, scenarios, args, budget_balance=True,
                          individual_rationality=True, ir_benchmark="I")
    try:
        prices = list(model.var["internal_price"].values())
        bounds = [(v.LB, v.UB) for v in prices]
        # Fit the settlement hour to each training sample before releasing all prices.
        for t, v in enumerate(prices):
            if t != 20:
                v.LB = v.UB = float(seed.iloc[t])
        model.m.Params.TimeLimit = args.warm_start_seconds
        model.m.optimize()
        candidate = None
        if model.m.SolCount:
            candidate = model._extract_stochastic_dp()
            variables = model.m.getVars()
            for v, value in zip(variables, model.m.getAttr("X", variables)):
                v.Start = value
        for v,(lo,hi) in zip(prices,bounds):
            v.LB,v.UB = lo,hi
        model.m.Params.TimeLimit = args.time_limit
        model.m.optimize()
        if model.m.Status not in (q.GRB.OPTIMAL,q.GRB.TIME_LIMIT):
            raise RuntimeError(f"Unexpected training status {model.m.Status}")
        status = "OPTIMAL" if model.m.Status == q.GRB.OPTIMAL else "TIME_LIMIT"
        if model.m.SolCount:
            return model._extract_stochastic_dp(), dict(search_status=status,source="free_price_search")
        return candidate, dict(search_status=status,source="restricted_candidate" if candidate else None)
    finally:
        model.m.dispose()


def main():
    args = Namespace(time_limit=30, warm_start_seconds=45, threads=4,
                     ir_benchmark="I", cvar_alpha=.8, cvar_weight=.5,
                     chance_probability=.8, chance_excess_margin=1.)
    data = q.load_community("base", day="d1")
    app, _ = q.day_data(data.raw["appliance_params"], data.raw["bus_params"],
                        data.raw["weekly_profiles"], data.day)
    rules = q.load_json("preference_uncertainty_params.json")
    def draw(n, seed):
        return q.draw_preference_scenarios(app, data.raw["params"], rules, n=n, seed=seed)
    training = draw(5, q.TRAIN_SEED)
    testing = draw(100, q.TEST_SEED)
    seed = pd.read_csv(q.ROOT/"data/q3_warm_prices.csv").set_index("hour")["risk_neutral"]
    out = q.ROOT/"results/q3_nested_fit"
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for n in (1, 3, 5):
        scenarios = [dict(s, probability=1/n) for s in training[:n]]
        start = perf_counter()
        result, record = train_nested(data, scenarios, args, seed)
        elapsed = perf_counter()-start
        row = dict(n=n, train_seconds=elapsed, **record)
        if result is not None:
            rows = q.evaluate(data, testing, {"risk_neutral":result}, args)
            rows.to_csv(out/f"test_n{n}.csv", index=False)
            assert len(rows)==100 and rows.status.eq("OPTIMAL").all()
            row.update(train_cost=result.meta["economics"]["expected_true_social_cost_DKK"],
                       test_cost=rows.cost_DKK.mean())
            result.hourly.to_csv(out/f"schedule_n{n}.csv", index=False)
        records.append(row)
        pd.DataFrame(records).to_csv(out/"comparison.csv",index=False)
        print(row, flush=True)

if __name__ == "__main__":
    main()
