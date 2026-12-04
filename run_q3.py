"""Reproduce the nominal, stochastic, and held-out comparisons for Q3."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from gurobipy import GRB

from src.data_loader import load_community
from src.model import Community
from src.scenario_generation import (
    day_data,
    draw_preference_scenarios,
    expected_preference_scenario,
    load_json,
)


ROOT = Path(__file__).resolve().parent
TRAIN_SEED = 1
TEST_SEED = 20261123
POLICIES = ("nominal", "risk_neutral", "cvar", "chance")


def build_model(data, scenarios, args, **settings):
    model = Community(
        data, contract_type="SDP", scenarios=scenarios,
        time_limit=args.time_limit, **settings,
    ).build()
    model.m.Params.Threads = args.threads
    return model


def train(data, scenarios, name, args, seed_prices):
    model = build_model(
        data, scenarios, args, budget_balance=True, individual_rationality=True,
        ir_benchmark=args.ir_benchmark,
        stochastic_constraints={
            "risk_formulation": "risk_neutral" if name == "nominal" else name,
            "risk_alpha": args.cvar_alpha,
            "risk_aversion": args.cvar_weight,
            "chance_probability": args.chance_probability,
            "chance_excess_margin": args.chance_excess_margin if name == "chance" else None,
        },
    )
    try:
        candidate = None
        if seed_prices is not None:
            variables = list(model.var["internal_price"].values())
            bounds = [(var.LB, var.UB) for var in variables]
            if len(seed_prices) != len(variables) or any(
                not low <= price <= high
                for price, (low, high) in zip(seed_prices, bounds)
            ):
                raise ValueError(f"{name}: invalid warm-start prices")

            for var, price in zip(variables, seed_prices):
                var.LB = var.UB = float(price)
            model.m.Params.TimeLimit = args.warm_start_seconds
            model.m.optimize()
            if model.m.SolCount and model.m.Status in (GRB.OPTIMAL, GRB.TIME_LIMIT):
                # Extract the validated fixed-tariff incumbent before releasing prices.
                all_vars = model.m.getVars()
                incumbent = model.m.getAttr("X", all_vars)
                candidate = model._extract_stochastic_dp()
                for var, value in zip(all_vars, incumbent):
                    var.Start = value
            for var, (low, high) in zip(variables, bounds):
                var.LB, var.UB = low, high
            model.m.Params.TimeLimit = args.time_limit

        try:
            result = model.solve()
            return result, {"search_status": result.status, "source": "free_price_search"}
        except RuntimeError:
            if model.m.SolCount or model.m.Status not in (GRB.TIME_LIMIT, GRB.INFEASIBLE):
                raise
            if model.m.Status == GRB.INFEASIBLE and candidate is not None:
                raise
            status = "TIME_LIMIT" if model.m.Status == GRB.TIME_LIMIT else "INFEASIBLE"
            source = "verified_fixed_candidate" if candidate is not None else None
            return candidate, {"search_status": status, "source": source}
    finally:
        model.m.dispose()


def evaluate(data, scenarios, policies, args):
    rows = []
    for name, policy in policies.items():
        tariff = policy.hourly["internal_price"].to_numpy()
        for scenario in scenarios:
            sid = str(scenario["id"])
            model = build_model(data, [scenario], args, fixed_prices={"community": tariff})
            try:
                row = {"policy": name, "scenario": sid}
                try:
                    result = model.solve()
                except RuntimeError:
                    if model.m.Status != GRB.TIME_LIMIT or model.m.SolCount:
                        raise
                    rows.append({**row, "status": "TIME_LIMIT_NO_SOLUTION"})
                    continue
                if not np.allclose(result.hourly["internal_price"], tariff, atol=1e-8, rtol=0):
                    raise RuntimeError(f"{name}: tariff changed in test scenario {sid}")
                scenario_result = result.scenario_results[sid]
                imports = result.hourly[f"s{sid}_community_import_from_net"]
                excess = result.hourly[f"s{sid}_community_excess_from_net"]
                rows.append({
                    **row, "status": result.status,
                    "cost_DKK": scenario_result["true_social_cost_DKK"],
                    "grid_bill_DKK": scenario_result["meter_cost_DKK"],
                    "balance_DKK": scenario_result["settlement_balance_DKK"],
                    "peak_import_kW": float(imports.max()),
                    "peak_excess_kW": float(excess.max()),
                    "excess_kWh": float(excess.sum()),
                })
            finally:
                model.m.dispose()
    return pd.DataFrame(rows)


def empirical_cvar(costs, alpha):
    """Average of the highest-cost 1-alpha fraction, with fractional weights."""
    ordered = np.sort(costs.to_numpy())[::-1]
    mass = len(ordered) * (1 - alpha)
    weights = np.clip(mass - np.arange(len(ordered)), 0, 1)
    return float(weights @ ordered / mass)


def summarize_tests(rows, args):
    summaries = []
    for name, group in rows.groupby("policy", sort=False):
        solved = group[group["status"].isin(("OPTIMAL", "TIME_LIMIT"))]
        row = {"policy": name, "evaluated": len(solved),
               "optimal": int((solved["status"] == "OPTIMAL").sum())}
        if len(solved) == args.test_count:
            row.update(
                mean_cost_DKK=solved["cost_DKK"].mean(),
                max_cost_DKK=solved["cost_DKK"].max(),
                cost_cvar_DKK=empirical_cvar(solved["cost_DKK"], args.cvar_alpha),
                mean_balance_DKK=solved["balance_DKK"].mean(),
                mean_peak_kW=solved["peak_import_kW"].mean(),
                fraction_with_excess=(solved["excess_kWh"] > 1e-6).mean(),
                fraction_within_margin=(
                    solved["peak_excess_kW"] <= args.chance_excess_margin + 1e-6
                ).mean(),
            )
        summaries.append(row)
    return pd.DataFrame(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "q3")
    parser.add_argument("--time-limit", type=float, default=60,
                        help="seconds per free-price solve or held-out scenario")
    parser.add_argument("--warm-start-seconds", type=float, default=40)
    parser.add_argument("--warm-prices", type=Path, default=ROOT / "data" / "q3_warm_prices.csv")
    parser.add_argument("--cold-start", action="store_true")
    parser.add_argument("--replay-task2", action="store_true",
                        help="validate the archived 380.00 DKK/day tariff with all Task 2 constraints")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--test-seed", type=int, default=TEST_SEED)
    parser.add_argument("--ir-benchmark", choices=("I", "R"), default="I")
    parser.add_argument("--cvar-alpha", type=float, default=0.8)
    parser.add_argument("--cvar-weight", type=float, default=0.5)
    parser.add_argument("--chance-probability", type=float, default=0.8)
    parser.add_argument("--chance-excess-margin", type=float, default=1.0,
                        help="maximum hourly excess in a protected scenario (kWh per one-hour interval)")
    args = parser.parse_args()
    if args.replay_task2 and args.cold_start:
        parser.error("--replay-task2 requires a saved tariff")
    if min(args.test_count, args.threads, args.time_limit, args.warm_start_seconds) <= 0:
        parser.error("test count, threads and time limits must be positive")
    if args.test_seed == TRAIN_SEED:
        parser.error("test seed must differ from the training seed")
    if not 0 <= args.cvar_alpha < 1:
        parser.error("CVaR confidence must be in [0, 1)")

    data = load_community("base", day="d1")
    app, _ = day_data(data.raw["appliance_params"], data.raw["bus_params"],
                      data.raw["weekly_profiles"], data.day)
    rules = load_json("preference_uncertainty_params.json")
    nominal = [{"id": "nominal", "probability": 1.0,
                "members": expected_preference_scenario(app, data.raw["params"])}]
    training = draw_preference_scenarios(app, data.raw["params"], rules, n=5, seed=TRAIN_SEED)
    testing = draw_preference_scenarios(app, data.raw["params"], rules, n=args.test_count, seed=args.test_seed)
    seeds = {} if args.cold_start else pd.read_csv(args.warm_prices).set_index("hour")
    if not args.cold_start and seeds.index.tolist() != list(range(data.members[0].n_hours)):
        parser.error("warm prices must list each hour in order")
    args.output.mkdir(parents=True, exist_ok=True)

    if args.replay_task2:
        model = build_model(
            data, training, args, budget_balance=True, individual_rationality=True,
            ir_benchmark=args.ir_benchmark,
            fixed_prices={"community": seeds["risk_neutral"].to_numpy()},
        )
        try:
            result = model.solve()
            result.save(args.output, tag="task2_replay")
            rows = [
                {"scenario": sid, "probability": metrics["probability"],
                 "community_cost_DKK": metrics["true_social_cost_DKK"],
                 "grid_bill_DKK": metrics["meter_cost_DKK"],
                 "manager_balance_DKK": metrics["settlement_balance_DKK"]}
                for sid, metrics in result.scenario_results.items()
            ]
            pd.DataFrame(rows).to_csv(args.output / "task2_replay_scenarios.csv", index=False)
            print(f"Task 2 fixed tariff: {result.objective:.6f} DKK/day", flush=True)
            print("Status:", result.status, flush=True)
        finally:
            model.m.dispose()
        return 0

    policies = {}
    training_summary = {}
    for name in POLICIES:
        scenarios = nominal if name == "nominal" else training
        column = "nominal" if name == "nominal" else "risk_neutral"
        seed = seeds[column] if column in seeds else None
        if name in ("cvar", "chance") and "risk_neutral" in policies:
            seed = policies["risk_neutral"].hourly["internal_price"]
        result, record = train(data, scenarios, name, args, seed)
        if result is not None:
            policies[name] = result
            result.save(args.output, tag=name)
            record.update(result.meta)
            record["result_status"] = result.status
            if name == "chance":
                record["in_sample_probability_within_margin"] = sum(
                    probability for sid, probability in result.scenario_probabilities.items()
                    if result.hourly[f"s{sid}_community_excess_from_net"].max()
                    <= args.chance_excess_margin + 1e-6
                )
        training_summary[name] = record
        print(f"{name}: {record['search_status']} ({record['source']})", flush=True)

    summary = {"training_seed": TRAIN_SEED, "training_scenarios": 5,
               "test_seed": args.test_seed, "test_scenarios": args.test_count,
               "ir_benchmark": args.ir_benchmark, "training": training_summary}
    if policies:
        pd.DataFrame({name: result.hourly["internal_price"] for name, result in policies.items()}).to_csv(
            args.output / "prices.csv", index_label="hour")
        rows = evaluate(data, testing, policies, args)
        rows.to_csv(args.output / "test_scenarios.csv", index=False)
        test_summary = summarize_tests(rows, args)
        test_summary.to_csv(args.output / "test_summary.csv", index=False)
        summary["complete"] = len(policies) == len(POLICIES) and bool(
            (test_summary["evaluated"] == args.test_count).all()
        )
    else:
        summary["complete"] = False
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
