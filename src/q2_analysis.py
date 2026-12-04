"""Question 2, step 3: compare DP with C and locate the indifferent member-hours.

The plotting functions are in ``plotting.py`` (``plot_q2_*``).

    python -m src.q2_analysis            # every figure and table of step 3 -> results/base/d1/DP_vs_C
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from gurobipy import GRB

from .data_loader import CommunityData, InputData
from .model import BatteryDisutilityConsumer, DisutilityConsumer, Results

TOL = 1e-4   # DKK/kWh for price comparisons, kWh for quantities

# LP-range check (see ``lp_range``)
EPS_COST = 1e-6     # DKK: a day plan within this of the member's optimal cost F_i* counts as optimal
TOL_Q = 1e-3        # kWh: an hourly range wider than this is a real indifference
LP_TOL = 1e-9       # Gurobi feasibility / optimality tolerance in the range LPs (default 1e-6 would loosen EPS_COST)


def net_consumption(res: Results, com: CommunityData) -> pd.DataFrame:
    """q_{i,t} = load - pv + charge - discharge, one column per member (rows = hours)."""
    h = res.hourly
    q = {}
    for m in com.members:
        cid = m.consumer_id
        q[cid] = h[f"{cid}_load"] - h[f"{cid}_pv"]
        if m.has_battery:
            q[cid] += h[f"{cid}_charge"] - h[f"{cid}_discharge"]
    return pd.DataFrame(q)


def price_table(res_c: Results, res_dp: Results, com: CommunityData) -> pd.DataFrame:
    """Hourly prices: day-ahead, discounted import/export, the dual of C, the posted price of DP.

    ``regime_C`` says what sets lambda^C in each hour:
      cap     : the cap binds,          lambda = p + (1-beta) tau_imp + rent
      import  : import below the cap,   lambda = p + (1-beta) tau_imp
      export  : the community exports, lambda = p - (1-beta) tau_exp
      none    : no exchange at the meter; lambda lies between the two and is set by a member
    """
    first, k = com.members[0], com.contract
    h = res_c.hourly
    t = pd.DataFrame(index=h.index)
    t["p"] = first.energy_price
    t["p_imp_disc"] = t["p"] + (1 - k.tariff_discount_ratio) * first.import_tariff
    t["p_exp_disc"] = t["p"] - (1 - k.tariff_discount_ratio) * first.export_tariff
    t["import_C"] = h["community_import"]
    t["export_C"] = h["community_export"]
    t["rent_C"] = h["dual_capacity"].abs()
    t["lambda_C"] = h["dual_internal_price"]
    t["x_DP"] = res_dp.hourly["dual_internal_price"]
    t["x_DP - lambda_C"] = t["x_DP"] - t["lambda_C"]
    t["regime_C"] = np.select(
        [t["rent_C"] > TOL, t["import_C"] > TOL, t["export_C"] > TOL],
        ["cap", "import", "export"], default="none")
    return t


def member_lp(member: InputData, price: np.ndarray) -> DisutilityConsumer:
    """The member's own problem of DP at fixed prices, built with the project's member model.

    The stand-alone model of Question 1 with the energy price replaced by the internal price x_t and
    zero tariffs buys and sells at x_t; that is the follower problem of DP (Community.build):
    same load bounds, daily energy, deviation, PV and battery constraints, and the same own cost
    x_t q_t + c_PV PV_t + c_L (delta+ + delta-). No community cap: the member only sees prices.
    The final SoC is set to the initial SoC, as in DP.
    """
    data = replace(member, energy_price=np.asarray(price, dtype=float), import_tariff=0.0, export_tariff=0.0,
                   battery_final_soc_kWh=member.battery_initial_soc_kWh if member.has_battery else None)
    cls = BatteryDisutilityConsumer if member.has_battery else DisutilityConsumer
    model = cls(data=data, name=f"BR_{member.consumer_id}", contract_type="R")
    model.build()
    model.m.Params.FeasibilityTol = LP_TOL
    model.m.Params.OptimalityTol = LP_TOL
    return model


def _solve(m, sense=None, expr=None) -> float:
    if expr is not None:
        m.setObjective(expr, sense)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"{m.ModelName}: LP ended with status {m.Status}")
    return m.ObjVal


def lp_range(res_dp: Results, com: CommunityData, eps_cost: float = EPS_COST, tol_q: float = TOL_Q,
             components: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Range of every member's hourly net consumption over its optimal day plans at the DP prices.

    For each member i:
      1. fix the posted prices x_t of the DP solution and solve the member's LP  ->  F_i*
      2. keep all member constraints and add  own cost <= F_i* + eps_cost
      3. for every hour t minimise and maximise q_t = load - pv + charge - discharge; the whole day
         plan may change in each of these LPs
    The ranges are computed hour by hour: the maxima of different hours are in general not
    reachable at the same time (a member that raises its load in one hour must lower it in another).

    With ``components`` the same is done for load, pv, charge and discharge, to separate a range
    of q (the member may change its exchange with the community) from changes inside the member
    that leave q unchanged.

    Returns (one row per member-hour, one row per member with the cost check).
    """
    x = res_dp.hourly["dual_internal_price"].to_numpy()
    q_all = net_consumption(res_dp, com)
    rows, checks = [], []
    for member in com.members:
        cid = member.consumer_id
        lp = member_lp(member, x)
        m, v, T = lp.m, lp.var, list(lp.T)
        F_star = _solve(m)

        q_dp = q_all[cid]
        F_dp = res_dp.meta["settlement"][cid]["total_cost_DKK"]
        checks.append({"member": cid, "F_star": F_star, "F_DP": F_dp, "F_DP - F_star": F_dp - F_star})

        m.addConstr(m.getObjective() <= F_star + eps_cost, name="optimal_face")
        expr = {"q": {t: v["load"][t] - v["pv"][t] for t in T}}
        if member.has_battery:
            for t in T:
                expr["q"][t] += v["charge"][t] - v["discharge"][t]
        if components:
            expr["load"] = {t: v["load"][t] for t in T}
            expr["pv"] = {t: v["pv"][t] for t in T}
            if member.has_battery:
                expr["charge"] = {t: v["charge"][t] for t in T}
                expr["discharge"] = {t: v["discharge"][t] for t in T}

        for t in T:
            row = {"member": cid, "hour": t, "x": x[t], "q_DP": float(q_dp.iloc[t])}
            for name, e in expr.items():
                row[f"{name}_min"] = _solve(m, GRB.MINIMIZE, e[t])
                row[f"{name}_max"] = _solve(m, GRB.MAXIMIZE, e[t])
            rows.append(row)

    df = pd.DataFrame(rows)
    names = [c[:-4] for c in df.columns if c.endswith("_min")]
    for n in names:
        df[f"{n}_width"] = df[f"{n}_max"] - df[f"{n}_min"]
    df = df.fillna({f"{n}_width": 0.0 for n in names})
    df["indifferent"] = df["q_width"] > tol_q
    if components:
        internal = df[[f"{n}_width" for n in names if n != "q"]].max(axis=1) > tol_q
        df["class"] = np.select([df["indifferent"], internal], ["net", "internal only"], default="unique")
        code = {"load": "L", "pv": "P", "charge": "B", "discharge": "B"}
        df["moves"] = df.apply(lambda r: "".join(dict.fromkeys(
            code[n] for n in names if n != "q" and r[f"{n}_width"] > tol_q)), axis=1)
    df["q_DP inside"] = (df["q_DP"] >= df["q_min"] - 1e-6) & (df["q_DP"] <= df["q_max"] + 1e-6)
    return df, pd.DataFrame(checks).set_index("member")


def lp_range_sensitivity(res_dp: Results, com: CommunityData, eps_list=(1e-8, 1e-7, 1e-6, 1e-5, 1e-4),
                         tol_list=(1e-5, 1e-4, 1e-3, 1e-2)) -> pd.DataFrame:
    """Number of indifferent member-hours for each cost tolerance (rows) and quantity tolerance (columns)."""
    out = {}
    for eps in eps_list:
        rg, _ = lp_range(res_dp, com, eps_cost=eps, components=False)
        out[eps] = {tol: int((rg["q_width"] > tol).sum()) for tol in tol_list}
    df = pd.DataFrame(out).T
    df.index.name, df.columns.name = "eps_cost (DKK)", "tol_q (kWh)"
    return df


def run_lp_range(community: str = "base", day: str = "d1", out: Path | None = None,
                 com: CommunityData | None = None, res_dp: Results | None = None) -> dict:
    """Run the LP-range check, save CSVs and the heatmap, and print the checks.

    Solves DP first unless a DP solution ``res_dp`` (of ``com``) is passed, as ``run_step3`` does.
    """
    from .data_loader import load_community
    from .model import CommunityOptimizationModel, load_dp_start
    from .plotting import plot_q2_lp_range

    com = com or load_community(community, day=day)
    out = out or Path(__file__).resolve().parents[1] / "results" / com.community / com.day / "DP_vs_C"
    out.mkdir(parents=True, exist_ok=True)
    res_dp = res_dp or CommunityOptimizationModel(com, "DP", dp_start=load_dp_start(com.community, com.day)).solve()

    rg, checks = lp_range(res_dp, com)
    sens = lp_range_sensitivity(res_dp, com)

    cols = ["member", "hour", "x", "q_DP", "q_min", "q_max", "q_width", "class", "moves"]
    rg[cols].to_csv(out / "lp_range.csv", index=False)
    checks.to_csv(out / "lp_range_cost_check.csv")
    sens.to_csv(out / "lp_range_sensitivity.csv")
    plot_q2_lp_range(rg, tol_q=TOL_Q, save_to=out / "lp_range.png")

    w = rg["q_width"]
    print(f"eps_cost = {EPS_COST:g} DKK, tol_q = {TOL_Q:g} kWh, LP tolerances {LP_TOL:g}; all LPs optimal")
    print(f"max |F_DP - F*| = {checks['F_DP - F_star'].abs().max():.2e} DKK; "
          f"q_DP inside its range in {rg['q_DP inside'].mean():.0%} of member-hours")
    print(f"widest range counted as unique: {w[w <= TOL_Q].max():.2e} kWh; "
          f"narrowest range counted as indifferent: {w[w > TOL_Q].min():.3f} kWh")
    print(f"\nclass of the member-hours:\n{rg['class'].value_counts().to_string()}")
    print(f"\nsensitivity, number of indifferent member-hours:\n{sens.to_string()}")
    print(f"\noutputs in {out}")
    return {"dp": res_dp, "ranges": rg, "checks": checks, "sensitivity": sens}


def summary_table(res_c: Results, res_dp: Results, com: CommunityData) -> pd.DataFrame:
    """Community totals of C and DP side by side (the numbers quoted in the report, step 3)."""
    cap = np.asarray(com.contract.capacity_limit_kW)

    def col(r: Results) -> dict:
        h, e = r.hourly, r.meta["economics"]
        imp = h["community_import"].to_numpy()
        return {"social cost (DKK)": r.objective, "paid to DSO (DKK)": e["dso_cost"],
                "daily import (kWh)": imp.sum(), "daily export (kWh)": h["community_export"].sum(),
                "daily load (kWh)": h["load"].sum(), "daily PV (kWh)": h["pv"].sum(),
                "hours above cap": int((imp - cap > TOL).sum()), "hours at cap": int((abs(imp - cap) <= TOL).sum()),
                "collected from members (DKK)": e["collected_from_members"],
                "manager surplus (DKK)": e["manager_budget_surplus"]}

    return pd.DataFrame({"C": col(res_c), "DP": col(res_dp)})


def run_step3(community: str = "base", day: str = "d1", out: Path | None = None) -> dict:
    """Solve C and DP and save every figure and table of Question 2, step 3.

    summary_C_vs_DP.csv, prices_C_vs_DP.csv (Table 7), net_exchange.png (Fig. 6),
    member_diff.png (Fig. 7), and the LP-range check: lp_range.png (Fig. 8) and its CSVs.
    """
    from .data_loader import load_community
    from .model import CommunityOptimizationModel, load_dp_start
    from .plotting import plot_q2_member_diff, plot_q2_net_exchange

    com = load_community(community, day=day)
    out = out or Path(__file__).resolve().parents[1] / "results" / com.community / com.day / "DP_vs_C"
    out.mkdir(parents=True, exist_ok=True)
    res_c = CommunityOptimizationModel(com, "C").solve()
    res_dp = CommunityOptimizationModel(com, "DP", dp_start=load_dp_start(com.community, com.day)).solve()

    summary = summary_table(res_c, res_dp, com)
    summary.to_csv(out / "summary_C_vs_DP.csv")
    price_table(res_c, res_dp, com).to_csv(out / "prices_C_vs_DP.csv")
    plot_q2_net_exchange(res_c, res_dp, com.contract.capacity_limit_kW, save_to=out / "net_exchange.png")
    q_c, q_dp = net_consumption(res_c, com), net_consumption(res_dp, com)
    plot_q2_member_diff(q_c, q_dp, save_to=out / "member_diff.png")
    print(f"{summary.to_string()}\nmax |q_DP - q_C| = {(q_dp - q_c).abs().to_numpy().max():.2f} kWh\n")

    return {"C": res_c, **run_lp_range(com=com, res_dp=res_dp, out=out)}


if __name__ == "__main__":
    run_step3()
