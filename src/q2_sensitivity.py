"""Question 2, sensitivity study: can a uniform price meet budget balance and individual rationality
as the contract terms change?

For every value of one contract term (the cap or the penalty), on the base-case data:

    C                      central dispatch, the reference
    DP                     uniform price, cap only
    DP + BB                uniform price, budget balance
    DP + BB + IR           uniform price, budget balance and individual rationality (against I)
    DP + BB + IR (slack)   two-sided slack: which members block, by how much (zero when a price exists)
    DP + BB + IR (disc)    one price per member

    python -m src.q2_sensitivity --param cap      # cap multiplier 0.5 ... 1.5 x the base cap (base 1.0)
    python -m src.q2_sensitivity --param alpha    # alpha = 50 ... 0.25 DKK/kWh (base 10)
    python -m src.q2_sensitivity --param cap --values 0.85 0.95     # refine around a breaking point

Axes and values follow the Q1 sensitivity (q1_sensitivity/), so the two studies can be read point by
point: the cap is a multiplier on the base cap (cap_scale; the same as f'/1.3 in Table 11, base f' = 1.3)
and alpha takes the same values as in Q1.

Every DP solve has the same settings as step 4: DP with the cap only is solved to proven optimality,
the variants with BB or IR stop at a 0.1 % gap or at the time limit (default 60 s). The slack variant is solved before the hard DP + BB + IR. If it meets every requirement
(zero slack), its solution is a feasible price for the hard variant and is given to it as MIP start,
so the hard variant cannot end without a solution at a point where a price exists.

Status of a variant that ends without a solution:
    infeasible   Gurobi proved that no price meets the requirements
    not found    the time limit ran out before any price was found; this proves nothing

The column ``verdict`` (DP + BB + IR rows) answers the question of the study, whether a uniform
price can meet BB and IR at that value:
    feasible     the hard variant, or the slack variant with zero slack, found a price
    infeasible   proven by Gurobi, or the slack variant, solved to optimality, still needs slack:
                 no price meets both, and the slack row names the blocking members and the amounts
    undecided    neither: no price found, and the slack variant was not solved to optimality

Writes results/base/d1/Q2_sensitivity/<param>.csv (one row per value and variant) and <param>.png/.pdf.
The values run replace their own rows in an existing <param>.csv and keep the others, so a few values can be
re-run with a longer time limit without repeating the sweep:

    python -m src.q2_sensitivity --param cap --values 0.65 0.8 0.9 2.0 --time-limit 300
The data files are never edited: each value is a copy of the loaded community with one contract term changed.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gurobipy import GRB

from .data_loader import CommunityData, load_community
from .model import Community, load_dp_start

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

DEFAULT_VALUES = {
    # multiplier on the base cap (base 1.0 = f' 1.3), the Q1 grid from tight to the point where the
    # cap no longer binds; 0.5 and 0.65 give the cap less daily energy than the community imports without it
    "cap": [0.5, 0.65, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5],
    # penalty alpha^DSO in DKK/kWh (base 10), the Q1 grid; all above the discounted import tariff (0.125),
    # so excess is never cheaper than import within the cap
    "alpha": [50.0, 20.0, 10.0, 5.0, 3.0, 2.0, 1.0, 0.5, 0.25],
}
LABELS = {"cap": "Cap multiplier (x base cap, 1.0 = 9.39 kW, log scale)", "alpha": r"Penalty $\alpha^{DSO}$ (DKK/kWh, log scale)"}
BASE = {"cap": 1.0, "alpha": 10.0}

STEPS = {   # variant -> keyword arguments of Community (uniform price, hard requirements unless stated)
    "DP": {},
    "DP + BB": {"budget_balance": True},
    "DP + BB + IR": {"budget_balance": True, "individual_rationality": True},
}
SLACK = {"budget_balance": True, "individual_rationality": True,
         "allow_infeasibility_slack": True, "slack_penalty": 1e4}
DISC = {"budget_balance": True, "individual_rationality": True, "price_discrimination": True}

TOL = 1e-3   # DKK or kWh: below this a gain, slack or exceedance counts as zero

# Categorical slots 1-3 of the reference palette for the three steps; per-member prices in neutral gray
COLORS = {"DP": "#257de0", "DP + BB": "#f47230", "DP + BB + IR": "#00b894", "DP + BB + IR (disc)": "#8c8c8c"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def vary(com: CommunityData, param: str, value: float) -> CommunityData:
    """A copy of the community with one contract term changed (Table 11, rule c)."""
    k = com.contract
    if param == "cap":
        # scale the cap and, with it, every member's individual cap of model I (sum of shares stays 1)
        f = value
        k = replace(
            k,
            capacity_limit_kW=k.capacity_limit_kW * f,
            capacity_limit_daily_energy_kWh=k.capacity_limit_daily_energy_kWh * f,
            capacity_limit_daily_energy_factor=k.capacity_limit_daily_energy_factor * f,
            individual_capacity_limit_kW={cid: cap * f for cid, cap in k.individual_capacity_limit_kW.items()},
        )
    elif param == "alpha":
        k = replace(k, penalty_DKK_per_kWh=value)
    else:
        raise ValueError(f"unknown parameter {param!r}")
    return replace(com, contract=k)


def _solve(com: CommunityData, contract_type: str, start: dict | None = None, **kw):
    """Solve one variant; (model, results) or (model, None) if no solution was found."""
    model = Community(com, contract_type, **kw).build()
    if start:
        model.set_start(start)
    try:
        return model, model.solve()
    except RuntimeError:
        return model, None   # the reason is in model.m.Status, read by _row


def _row(param, value, variant, model, res, cost_C) -> dict:
    row = {"param": param, "value": value, "variant": variant}
    if res is None:
        proven = model.m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD)
        return {**row, "status": "infeasible" if proven else "not found",
                "runtime_s": round(float(model.m.Runtime), 2)}
    h, e, s = res.hourly, res.meta["economics"], res.meta["settlement"]
    cap = np.asarray(h["capacity"])
    excess = np.clip(h["community_import"].to_numpy() - cap, 0, None)
    gain_I = {cid: v["gain_vs_I_DKK"] for cid, v in s.items()}
    gain_R = {cid: v["gain_vs_R_DKK"] for cid, v in s.items()}
    short = {cid: -v["ir_gain_DKK"] for cid, v in s.items() if v.get("ir_gain_DKK", 0) < -TOL}
    return {
        **row,
        "status": res.status.replace("_", " ").lower(),
        "cost_DKK": res.objective,
        "cost_above_C_DKK": res.objective - cost_C,
        "mip_gap_pct": 100 * res.meta["solver"]["mip_gap"],
        "runtime_s": res.meta["solver"]["runtime_s"],
        "manager_surplus_DKK": e["manager_budget_surplus"],
        "penalty_paid_DKK": e["excess_penalty_cost"],
        "hours_above_cap": int((excess > TOL).sum()),
        "energy_above_cap_kWh": float(excess.sum()),
        "worse_off_than_I": int(sum(g < -TOL for g in gain_I.values())),
        "worse_off_than_R": int(sum(g < -TOL for g in gain_R.values())),
        "IR_shortfall_DKK": float(sum(short.values())),
        "blocking_members": "; ".join(f"{cid} {v:.2f}" for cid, v in sorted(short.items(), key=lambda x: -x[1])),
        "BB_violation_DKK": e.get("slack_BB_deficit_DKK", 0.0) + e.get("slack_BB_surplus_DKK", 0.0),
    }


def run_value(com: CommunityData, param: str, value: float, limits: dict) -> list[dict]:
    """C, the three steps, the slack diagnosis, and per-member prices, for one value."""
    cv = vary(com, param, value)
    rows = []
    _, res_C = _solve(cv, "C")
    cost_C = res_C.objective
    rows.append(_row(param, value, "C", None, res_C, cost_C))
    for name in ("DP", "DP + BB"):
        kw = dict(STEPS[name])
        if name == "DP" and value == BASE[param]:
            kw["dp_start"] = load_dp_start(com.community, com.day)   # the same solution as in steps 3 and 4
        model, res = _solve(cv, "DP", **limits, **kw)
        rows.append(_row(param, value, name, model, res, cost_C))

    # Slack first: with zero slack its price meets BB and IR, so it is a start for the hard variant
    slack_model, slack_res = _solve(cv, "DP", **limits, **SLACK)
    slack_row = _row(param, value, "DP + BB + IR (slack)", slack_model, slack_res, cost_C)
    start = None
    if slack_res is not None and slack_row["IR_shortfall_DKK"] + slack_row["BB_violation_DKK"] < TOL:
        start = {v.VarName: v.X for v in slack_model.m.getVars()}
    model, res = _solve(cv, "DP", start=start, **limits, **STEPS["DP + BB + IR"])
    hard_row = _row(param, value, "DP + BB + IR", model, res, cost_C)
    hard_row["verdict"] = _verdict(hard_row, slack_row)
    rows.append(hard_row)
    rows.append(slack_row)

    model, res = _solve(cv, "DP", **limits, **DISC)
    rows.append(_row(param, value, "DP + BB + IR (disc)", model, res, cost_C))
    return rows


def _verdict(hard: dict, slack: dict) -> str:
    """Can a uniform price meet BB and IR at this value? (see the module docstring)"""
    violation = slack.get("IR_shortfall_DKK", 0.0) + slack.get("BB_violation_DKK", 0.0)
    if hard["status"] not in ("infeasible", "not found"):
        return "feasible"
    if slack["status"] not in ("infeasible", "not found") and violation < TOL:
        return "feasible"      # the slack variant found a price that needs no slack
    if hard["status"] == "infeasible":
        return "infeasible"
    if slack["status"] == "optimal" and violation >= TOL:
        return "infeasible"
    return "undecided"


def plot(df: pd.DataFrame, param: str, save_to: Path | None = None) -> plt.Figure:
    """Cost above C of each step (top) and the slack the best uniform price needs (bottom)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.8), sharex=True, height_ratios=(3, 2))
    values = np.sort(df.value.unique())
    for name in ["DP", "DP + BB", "DP + BB + IR", "DP + BB + IR (disc)"]:
        d = df[df.variant == name].set_index("value").reindex(values)
        solved = ~d.status.isin(["infeasible", "not found"])
        # NaN where there is no solution, so the line breaks instead of bridging the gap
        y = d.cost_above_C_DKK.where(solved)
        style = dict(color=COLORS[name], linewidth=2, marker="o", markersize=5, zorder=3)
        if "disc" in name:
            style.update(linestyle="--", label="DP + BB + IR, per-member prices")
        else:
            style["label"] = name + (" (uniform price)" if name == "DP + BB + IR" else "")
        ax1.plot(values, y.to_numpy(dtype=float), **style)
        # open marker: stopped at the time limit, the cost is an upper bound (not proven optimal)
        tl = (d.status == "time limit").to_numpy()
        if tl.any():
            ax1.scatter(values[tl], y.to_numpy(dtype=float)[tl], marker="o", s=34, zorder=4,
                        facecolors="white", edgecolors=COLORS[name], linewidths=1.5)
        for status, marker, text in (("infeasible", "x", "no price exists"),
                                     ("not found", "s", "no price found (undecided)")):
            bad = d.index[d.status == status]
            if len(bad):
                ax1.scatter(bad, np.zeros(len(bad)), marker=marker, s=60, zorder=4,
                            facecolors="none" if marker == "s" else COLORS[name], edgecolors=COLORS[name],
                            label=f"{name}: {text}")
    ax1.scatter([], [], marker="o", s=34, facecolors="white", edgecolors=TEXT_2, linewidths=1.5,
                label="open marker: time limit reached (upper bound)")
    ax1.set_ylabel("Cost above $\\mathcal{C}$ (DKK/day)", color=TEXT_2)

    # Slack the best uniform price needs: IR shortfall plus BB violation, from the slack variant
    sl = df[df.variant == "DP + BB + IR (slack)"].set_index("value").reindex(values)
    ir = sl.IR_shortfall_DKK.fillna(0.0).to_numpy(dtype=float)
    bb = sl.BB_violation_DKK.fillna(0.0).to_numpy(dtype=float) if "BB_violation_DKK" in sl else np.zeros(len(values))
    proven = (sl.status == "optimal").to_numpy()
    widths = (0.3 if param == "alpha" else 0.06) * values      # equal width on the log axis
    for mask, kw in ((proven, {}), (~proven, dict(alpha=0.45, hatch="///", edgecolor="white", linewidth=0))):
        if mask.any():
            w = widths[mask] if np.ndim(widths) else widths
            ax2.bar(values[mask], ir[mask], width=w, color=COLORS["DP + BB + IR"], zorder=3, **kw)
            ax2.bar(values[mask], bb[mask], bottom=ir[mask], width=w, color=COLORS["DP + BB"], zorder=3, **kw)
    top = max(float((ir + bb).max()), 1.0)
    ax2.set_ylim(0, top * 1.25)                                # room for the labels above the bars
    for v, r, total in zip(values, sl.itertuples(), ir + bb):
        n = len([b for b in str(r.blocking_members).split(";") if b.strip() and b.strip() != "nan"])
        if total >= TOL:
            ax2.annotate(f"{n} blocking", (v, total), textcoords="offset points", xytext=(0, 3),
                         ha="center", fontsize=8, color=TEXT_2)
    ax2.set_ylabel("Slack needed by the best\nuniform price (DKK/day)", color=TEXT_2)
    ax2.set_xlabel(LABELS[param], color=TEXT_2)
    from matplotlib.patches import Patch
    ax2.legend(handles=[Patch(color=COLORS["DP + BB + IR"], label="IR shortfall"),
                        Patch(color=COLORS["DP + BB"], label="BB violation"),
                        Patch(facecolor=COLORS["DP + BB + IR"], alpha=0.45, hatch="///", edgecolor="white",
                              label="not proven minimal (time limit)")],
               frameon=False, fontsize=8, loc="upper left", labelcolor=TEXT, ncol=3)

    for ax in (ax1, ax2):
        ax.axvline(BASE[param], color=GRID, linewidth=1, zorder=1)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT_2, length=0)
    ax1.text(BASE[param], 0.0, " base case", transform=ax1.get_xaxis_transform(), fontsize=8,
             color=TEXT_2, va="bottom")
    # log axis: alpha 0.25 ... 50 and cap 0.5 ... 5, a linear axis would squeeze the low values together
    ax2.set_xscale("log")
    if param == "alpha":
        ax2.invert_xaxis()      # lower penalty to the right: the contract gets weaker left to right
    ax2.set_xticks(values, [f"{v:g}" for v in values])
    ax2.minorticks_off()
    # legend of the top panel above the plot, clear of the data
    ax1.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2,
               labelcolor=TEXT)
    fig.tight_layout()
    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to.with_suffix(".png"), dpi=200)
        fig.savefig(save_to.with_suffix(".pdf"))
    return fig


def main(param: str, values: list[float], limits: dict, community: str = "base", day: str = "d1") -> pd.DataFrame:
    com = load_community(community, day=day)
    out = RESULTS_DIR / community / day / "Q2_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    csv = out / f"{param}.csv"
    # rows of values not run now are kept; the values run now replace their old rows
    old = pd.read_csv(csv) if csv.exists() else pd.DataFrame(columns=["value"])
    old = old[~old["value"].isin(values)]

    def merged(rows: list[dict]) -> pd.DataFrame:
        return pd.concat([old, pd.DataFrame(rows)], ignore_index=True).sort_values("value", kind="stable")

    rows = []
    for value in values:
        t0 = time.time()
        new = run_value(com, param, value, limits)
        for r in new:
            r["time_limit_s"] = limits["time_limit"]   # values can be re-run with another limit
        rows += new
        merged(rows).to_csv(csv, index=False)   # saved after every value
        summary = ", ".join(f"{r['variant']}: {r['status']}" for r in new[1:])
        summary += f" | uniform price: {next(r['verdict'] for r in new if 'verdict' in r)}"
        print(f"[{param} = {value}] {time.time() - t0:.0f} s | {summary}", flush=True)
    df = merged(rows)
    plot(df, param, save_to=out / param)
    print(f"\noutputs in {out}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--param", choices=("cap", "alpha"), required=True)
    ap.add_argument("--values", type=float, nargs="+", help="values to sweep (default: a coarse sweep)")
    ap.add_argument("--time-limit", type=float, default=60.0, help="Gurobi time limit per DP solve (s), as in step 4")
    ap.add_argument("--community", default="base")
    ap.add_argument("--day", default="d1")
    ap.add_argument("--plot-only", action="store_true", help="redraw <param>.png/.pdf from the saved <param>.csv")
    args = ap.parse_args()
    if args.plot_only:
        out = RESULTS_DIR / args.community / args.day / "Q2_sensitivity"
        plot(pd.read_csv(out / f"{args.param}.csv"), args.param, save_to=out / args.param)
        raise SystemExit
    limits = dict(time_limit=args.time_limit)
    main(args.param, args.values or DEFAULT_VALUES[args.param], limits, args.community, args.day)
