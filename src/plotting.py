"""Matplotlib figures for the input data and the optimisation results.

Every function returns the ``Figure`` and optionally saves it, so the same code works in a
script (``python main.py``) and in a notebook (``plot_schedule(results, data);``).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .data_loader import InputData
from .model import Results


def _finish(fig: plt.Figure, save_to: Path | str | None) -> plt.Figure:
    fig.tight_layout()
    if save_to is not None:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=150)
    return fig


def plot_inputs(data: InputData, save_to: Path | str | None = None) -> plt.Figure:
    """Hourly prices (with tariffs) and available PV / load preferences, side by side."""
    h = data.hours
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))

    ax1.step(h, data.energy_price, where="mid", label="energy price", color="k")
    ax1.step(h, data.energy_price + data.import_tariff, where="mid", ls="--", label="price + import tariff")
    ax1.step(h, data.energy_price - data.export_tariff, where="mid", ls=":", label="price - export tariff")
    ax1.set(xlabel="hour", ylabel="DKK/kWh", title="Electricity prices")
    ax1.legend(fontsize=8)

    ax2.fill_between(h, data.pv_available, step="mid", alpha=0.4, color="orange", label="PV available")
    ax2.axhline(data.load_max_kWh, color="C3", ls="--", label="max load")
    if data.load_min_kWh > 0:
        ax2.axhline(data.load_min_kWh, color="C3", ls=":", label="min load")
    if data.reference_load is not None:
        ax2.step(h, data.reference_load, where="mid", color="C0", label="reference load")
    ax2.set(xlabel="hour", ylabel="kWh/h", title="PV and load preferences")
    ax2.legend(fontsize=8)
    fig.suptitle(f"Input data - {data.question}", fontsize=11)
    return _finish(fig, save_to)


def plot_schedule(results: Results, data: InputData, save_to: Path | str | None = None) -> plt.Figure:
    """Optimal schedule: load, PV used, import/export, with prices on a second axis."""
    hr = results.hourly
    h = hr.index.to_numpy()
    fig, ax = plt.subplots(figsize=(11, 4.2))

    width = 0.8
    if "load" in hr:
        ax.bar(h, hr["load"], width, color="C0", alpha=0.7, label="load")
    if "pv" in hr:
        ax.bar(h, -hr["pv"], width, color="orange", alpha=0.7, label="PV used (negative = generation)")
    if "pv_available" in hr and "pv" in hr:
        ax.step(h, -hr["pv_available"], where="mid", color="orange", ls="--", lw=1, label="PV available")
    if "import" in hr and "export" in hr:
        ax.plot(h, hr["import"] - hr["export"], "k.-", label="net import (+) / export (-)")
    if "reference_load" in hr:
        ax.step(h, hr["reference_load"], where="mid", color="C0", ls=":", label="reference load")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(xlabel="hour", ylabel="kWh/h", title=f"Optimal schedule - {results.question} (cost {results.objective:.1f} DKK)")

    ax2 = ax.twinx()
    ax2.step(h, hr["price"], where="mid", color="C3", lw=1.2, label="energy price")
    ax2.set_ylabel("DKK/kWh", color="C3")

    lines, labels = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(lines + l2, labels + lb2, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    return _finish(fig, save_to)


def plot_duals(results: Results, data: InputData, save_to: Path | str | None = None) -> plt.Figure:
    """Hourly dual variables (all ``dual_*`` columns) against the price signals."""
    hr = results.hourly
    dual_cols = [c for c in hr.columns if c.startswith("dual_")]
    fig, ax = plt.subplots(figsize=(11, 4))
    h = hr.index.to_numpy()
    for c in dual_cols:
        ax.step(h, hr[c], where="mid", label=c.removeprefix("dual_"))
    ax.step(h, data.energy_price + data.import_tariff, where="mid", color="grey", ls="--", lw=1, label="price + import tariff")
    ax.step(h, data.energy_price - data.export_tariff, where="mid", color="grey", ls=":", lw=1, label="price - export tariff")
    ax.set(xlabel="hour", ylabel="DKK/kWh", title=f"Dual variables - {results.question}")
    ax.legend(fontsize=8, ncol=3)
    return _finish(fig, save_to)


def plot_scenario_comparison(
    runs: dict[str, Results], metric: str = "objective", save_to: Path | str | None = None
) -> plt.Figure:
    """Bar chart of one metric across scenarios. ``metric`` is ``"objective"`` or the name of an
    hourly column whose daily sum is compared (e.g. ``"import"``, ``"export"``, ``"load"``)."""
    names = list(runs)
    if metric == "objective":
        values = [r.objective for r in runs.values()]
        ylabel = "daily cost [DKK]"
    else:
        values = [r.hourly[metric].sum() for r in runs.values()]
        ylabel = f"daily {metric} [kWh]"
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(names)), 3.8))
    ax.bar(names, values, color="C0")
    ax.set(ylabel=ylabel, title=f"Scenario comparison - {metric}")
    ax.tick_params(axis="x", rotation=20)
    return _finish(fig, save_to)

def plot_price_ladder(results: Results, data: InputData, save_to: Path | str | None = None) -> plt.Figure:
    """Task 1f: Optimal schedule and price ladder. lambda_t is plotted in the KKT convention, i.e. lambda_t = -Pi of the balance constraint (DKK/kWh).
    """
    h = data.hours
    r = results.hourly
    p_imp = data.energy_price + data.import_tariff
    p_exp = data.energy_price - data.export_tariff
    lam = -r["dual_balance"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    ax1.fill_between(h, data.pv_available, step="mid", alpha=0.25, color="orange", label="PV available")
    ax1.step(h, r["pv"], where="mid", color="orange", label="PV produced")
    ax1.step(h, r["load"], where="mid", color="k", label="load")
    ax1.bar(h, r["import"], width=0.4, color="C0", alpha=0.7, label="import")
    ax1.bar(h, -r["export"], width=0.4, color="C2", alpha=0.7, label="export (negative)")
    ax1.axhline(0, color="grey", lw=0.5)
    ax1.set(ylabel="kWh/h", title=f"Optimal schedule - {data.question}")
    ax1.legend(fontsize=8, ncol=3)

    ax2.step(h, p_imp, where="mid", color="C0", ls="--", label=r"$p_t^{imp}$")
    ax2.step(h, p_exp, where="mid", color="C2", ls="--", label=r"$p_t^{exp}$")
    if data.consumption_utility is not None:
        ax2.axhline(data.consumption_utility, color="k", ls=":", label=r"$u^L$")
    ax2.axhline(data.pv_marginal_cost, color="orange", ls=":", label=r"$c^{PV}$")
    ax2.plot(h, lam, "o", color="C3", label=r"$\lambda_t$")
    ax2.set(xlabel="hour", ylabel="DKK/kWh", title="Price ladder and dual of the power balance")
    ax2.set_xticks(h)
    ax2.legend(fontsize=8, ncol=3)
    return _finish(fig, save_to)


# ----------------------------------------------------------------------------- Question 2, step 3
# Same colour for the same model in every figure of the report. C keeps its Q1 colour (teal);
# I (orange) and R (grey) are reserved for Q1, so DP gets violet.
# If the Q1 plotting code used other hex values, change them here only.
Q2_COLORS = {"C": "#16808c", "DP": "#6250d6", "ref": "#52514e", "band": "#dcdad5", "cap": "#f1efe9"}


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#ebeae6", lw=0.6)
    ax.set_axisbelow(True)


def plot_q2_net_exchange(res_c: Results, res_dp: Results, cap, save_to: Path | str | None = None) -> plt.Figure:
    """Net import at the connection point (import - export) under C and DP, against the cap."""
    h = res_c.hourly.index.to_numpy()
    net = lambda r: r.hourly["community_import"] - r.hourly["community_export"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.step(h, cap, where="mid", color=Q2_COLORS["ref"], ls="--", lw=1.2, label=f"Cap ({float(cap[0]):.2f} kW)")
    ax.step(h, net(res_c), where="mid", color=Q2_COLORS["C"], lw=2.5, label="C")
    ax.step(h, net(res_dp), where="mid", color=Q2_COLORS["DP"], lw=1.5, ls=(0, (4, 2)), label="DP")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set(xlabel="Hour", ylabel="Net import, import - export (kWh/h)", xlim=(-0.5, h[-1] + 0.5), xticks=h[::2])
    ax.set_title("Price signals reproduce the central dispatch at the meter", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    _style(ax)
    return _finish(fig, save_to)


def plot_q2_member_diff(q_c, q_dp, save_to: Path | str | None = None) -> plt.Figure:
    """Member x hour map of q_DP - q_C: where the individual schedules differ."""
    diff = (q_dp - q_c).T                       # members x hours
    lim = max(float(np.abs(diff.to_numpy()).max()), 1e-6)
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(diff.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set(xticks=range(diff.shape[1]), yticks=range(len(diff)), yticklabels=diff.index, xlabel="Hour")
    ax.tick_params(labelsize=7)
    ax.set_title("Member schedules differ although the community total is identical", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.85).set_label("Net consumption, DP minus C (kWh)", fontsize=8)
    return _finish(fig, save_to)


def plot_q2_lp_range(rg, tol_q: float = 1e-3, save_to: Path | str | None = None) -> plt.Figure:
    """Member x hour map of the width of the optimal range of q_{i,t} at the DP prices (from q2_analysis.lp_range).

    Cells at or below ``tol_q`` are drawn as unique; a dot marks member-hours where only variables
    inside the member move (q unchanged).
    """
    from matplotlib.colors import ListedColormap

    members = list(dict.fromkeys(rg["member"]))
    width = rg.pivot(index="member", columns="hour", values="q_width").loc[members]
    shown = width.where(width > tol_q)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.imshow(np.zeros_like(width.to_numpy()), cmap=ListedColormap(["#f7f6f3"]), aspect="auto")
    blues = ListedColormap(plt.cm.Blues(np.linspace(0.25, 1.0, 256)))   # light end stays distinct from "unique"
    im = ax.imshow(shown.to_numpy(), cmap=blues, vmin=0, vmax=float(np.nanmax(width.to_numpy())), aspect="auto")
    if "class" in rg:
        cls = rg.pivot(index="member", columns="hour", values="class").loc[members]
        for i in range(cls.shape[0]):
            for j in range(cls.shape[1]):
                if cls.iat[i, j] == "internal only":
                    ax.plot(j, i, "o", ms=3, color=Q2_COLORS["ref"])
    ax.set_xticks(np.arange(-0.5, width.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, width.shape[0]), minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="minor", length=0)
    ax.set(xticks=range(width.shape[1]), yticks=range(len(members)), yticklabels=members, xlabel="Hour")
    ax.tick_params(labelsize=7)
    n = int((width > tol_q).to_numpy().sum())
    ax.set_title(f"Net consumption is not unique in {n} of {width.size} member-hours at the DP prices", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.85).set_label("Width of the optimal range of net consumption (kWh)", fontsize=8)
    return _finish(fig, save_to)
