"""Question 2, step 4: compare the pricing variants with C and with the members' outside options.

Reads the results that ``main.py`` writes, so run the five cases first:

    python main.py --formulation C
    python main.py --formulation DP
    python main.py --formulation DP --bb
    python main.py --formulation DP --bb --ir
    python main.py --formulation DP --bb --ir --disc

Then

    python -m src.q2_comparison            # -> results/base/d1/Q2_step4/

writes

    community_table.csv          one column per variant: cost, cost above C, manager surplus,
                                 congestion, shifted load, members worse off, solver status
    member_gains.csv             each member's gain against I and against R, per variant
    member_gains.png / .pdf      grouped bars of those gains (two panels: against I, against R)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# Folder written by main.py -> label used in the table and the figure (order = order of the columns)
VARIANTS = {
    "C": r"$\mathcal{C}$",
    "DP": "DP cap only",
    "DP_BB": "DP + BB",
    "DP_BB_IR_I": "DP + BB + IR",
    "DP_BB_IR_I_disc": "DP + BB + IR (per-member prices)",
}
# The three steps the assignment asks to decompose; these are the bars of the figure
STEPS = ["DP", "DP_BB", "DP_BB_IR_I"]

# Members ordered by asset class, then by disutility slope (not alphabetically)
ASSET_CLASSES = [("", "No asset"), ("_PV", "PV"), ("_B", "Battery"), ("_PVB", "PV + battery")]
MEMBER_ORDER = [f"C{slope}{suffix}" for suffix, _ in ASSET_CLASSES for slope in (1, 2, 3, 4)]

WORSE_OFF_TOL = 1e-3   # DKK: a gain below -1e-3 counts as worse off (solver round-off is ~1e-6)
EXCEED_TOL = 1e-3      # kW: an import above the cap by more than this counts as an exceedance

# Categorical slots 1-3 of the reference palette (validated: CVD and normal-vision separation pass)
COLORS = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------------- reading
def _read_summary(path: Path) -> dict[str, str]:
    """``key : value`` lines of a *_summary.txt (units stripped)."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            out[key.strip()] = value.replace("DKK", "").strip()
    return out


def load_run(folder: Path) -> dict:
    """Settlement, hourly results and summary of one run folder written by main.py."""
    comm = folder / "community"
    if not comm.exists():
        raise FileNotFoundError(f"{comm} not found: run main.py for this case first (see the module docstring).")
    return {
        "settlement": pd.read_csv(next(comm.glob("*_settlement.csv")), index_col=0),
        "hourly": pd.read_csv(next(comm.glob("*_hourly.csv")), index_col=0),
        "summary": _read_summary(next(comm.glob("*_summary.txt"))),
    }


# ------------------------------------------------------------------------------ the table
def community_table(runs: dict[str, dict]) -> pd.DataFrame:
    """One column per variant, one row per metric of the community as a whole."""
    cost_C = float(runs["C"]["summary"]["objective"])
    cols = {}
    for key, run in runs.items():
        s, h, st = run["settlement"], run["hourly"], run["summary"]
        cost = float(st["objective"])
        excess = (h["community_import"] - h["capacity"]).clip(lower=0)
        shifted = sum(h[c].sum() for c in h.columns if c.endswith("_delta_pos"))
        gap = float(st.get("mip_gap", 0.0))
        cols[VARIANTS[key]] = {
            "Status": st["status"].replace("_", " ").lower(),
            "Community cost (DKK)": cost,
            "Cost above C (DKK)": cost - cost_C,
            "Paid to the DSO (DKK)": float(st["dso_cost"]),
            "Manager surplus (DKK)": float(st["manager_budget_surplus"]),
            "Hours above the cap": int((excess > EXCEED_TOL).sum()),
            "Peak import (kW)": float(h["community_import"].max()),
            "Load shifted (kWh)": float(shifted),
            "Members worse off than I": int((s["gain_vs_I_DKK"] < -WORSE_OFF_TOL).sum()),
            "Members worse off than R": int((s["gain_vs_R_DKK"] < -WORSE_OFF_TOL).sum()),
            "Optimality gap (%)": 100 * gap if key != "C" else np.nan,
            "Solve time (s)": float(st["runtime_s"]) if "runtime_s" in st else np.nan,
        }
    return pd.DataFrame(cols)


# ------------------------------------------------------------------------------ the figure
def member_gains(runs: dict[str, dict]) -> pd.DataFrame:
    """Gain of every member against I and against R, one column per (benchmark, variant)."""
    data = {}
    for bench in ("I", "R"):
        for key in STEPS:
            data[(bench, VARIANTS[key])] = runs[key]["settlement"][f"gain_vs_{bench}_DKK"]
    return pd.DataFrame(data).reindex(MEMBER_ORDER)


def plot_member_gains(gains: pd.DataFrame, save_to: Path | None = None) -> plt.Figure:
    """Grouped bars: each member's gain against I (top) and R (bottom) after each requirement."""
    labels = [VARIANTS[k] for k in STEPS]
    n_members, n_var = len(MEMBER_ORDER), len(labels)
    x = np.arange(n_members)
    slot = 0.8 / n_var                 # width of one bar's slot inside a member's group
    width = slot * 0.85                # leaves a surface gap between adjacent bars

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True)
    titles = {"I": r"Gain against $\mathcal{I}$ (signing the contract alone)",
              "R": r"Gain against $\mathcal{R}$ (no contract)"}
    for ax, bench in zip(axes, ("I", "R")):
        for j, label in enumerate(labels):
            ax.bar(x + (j - (n_var - 1) / 2) * slot, gains[(bench, label)], width=width,
                   color=COLORS[j], label=label, zorder=3)
        ax.axhline(0, color=TEXT, linewidth=1, zorder=4)
        ax.set_title(titles[bench], loc="left", fontsize=11, color=TEXT, pad=18)
        ax.set_ylabel("DKK per day", color=TEXT_2)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT_2, length=0)
        # separate the four asset classes and name them
        for k in range(1, len(ASSET_CLASSES)):
            ax.axvline(4 * k - 0.5, color=GRID, linewidth=1, zorder=1)
    for k, (_, name) in enumerate(ASSET_CLASSES):
        axes[0].text(4 * k + 1.5, 1.0, name, transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", fontsize=9, color=TEXT_2)
    axes[1].set_xticks(x, MEMBER_ORDER, rotation=0, fontsize=8.5)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=n_var, frameon=False,
                   fontsize=9.5, labelcolor=TEXT)
    fig.text(0.01, 0.005, "Above 0: the member is better off in the community. "
             "Members ordered by asset class, then by disutility slope (C1 = 0.25 ... C4 = 2.0 DKK/kWh).",
             fontsize=8.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to.with_suffix(".png"), dpi=200)
        fig.savefig(save_to.with_suffix(".pdf"))
    return fig


# ------------------------------------------------------------------------------------ run
def main(community: str = "base", day: str = "d1") -> None:
    base = RESULTS_DIR / community / day
    out = base / "Q2_step4"
    out.mkdir(parents=True, exist_ok=True)
    runs = {key: load_run(base / key) for key in VARIANTS}

    table = community_table(runs)
    table.to_csv(out / "community_table.csv")

    gains = member_gains(runs)
    gains.to_csv(out / "member_gains.csv")
    plot_member_gains(gains, save_to=out / "member_gains")

    with pd.option_context("display.width", 200, "display.max_columns", 10):
        print(table.map(lambda v: v if isinstance(v, str) else round(v, 2)).to_string())
    print(f"\noutputs in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--community", default="base")
    ap.add_argument("--day", default="d1")
    args = ap.parse_args()
    main(args.community, args.day)
