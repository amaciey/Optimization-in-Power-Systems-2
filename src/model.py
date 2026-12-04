from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

from .data_loader import CommunityData, ContractData, InputData, apply_scenario_to_community


@dataclass
class Results:
    """Primal and dual solution of one model run."""

    question: str
    status: str
    objective: float
    hourly: pd.DataFrame                   # one row per hour: variables, prices, hourly duals
    duals: dict[str, float] = field(default_factory=dict)   # duals of non-hourly constraints
    meta: dict = field(default_factory=dict)                 # anything else worth keeping (scenario name, ...)

    def save(self, folder: Path | str, tag: str = "") -> None:
        """Write ``hourly`` to CSV and the scalar values to a small text file."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{self.question}{'_' + tag if tag else ''}"
        self.hourly.to_csv(folder / f"{stem}_hourly.csv", index_label="hour")
        with open(folder / f"{stem}_summary.txt", "w", encoding="utf-8") as f:
            f.write(f"status    : {self.status}\nobjective : {self.objective:.4f} DKK\n")
            for k, v in self.duals.items():
                f.write(f"dual[{k}] : {v:.4f}\n")

            for k, v in self.meta.get("economics", {}).items():
                f.write(f"{k:<17}: {v:.4f} DKK\n")
            for k, v in self.meta.get("solver", {}).items():
                f.write(f"{k:<17}: {v}\n")

    def __str__(self) -> str:
        cols = [c for c in self.hourly.columns if not c.startswith("dual_")]
        return (
            f"status: {self.status} | objective: {self.objective:.2f} DKK\n"
            f"daily totals (kWh): " + ", ".join(f"{c}={self.hourly[c].sum():.1f}" for c in cols if c in ("import", "export", "load", "pv"))
            + (f"\nduals: {self.duals}" if self.duals else "")
        )


@dataclass
class StochasticResults:
    """Solution of an SDP extensive-form model.

    The common price decision is in ``hourly``; scenario-specific recourse is
    retained both in ``hourly`` and in ``scenario_results``.
    """

    question: str
    status: str
    objective: float
    hourly: pd.DataFrame
    scenario_results: dict[str, dict]
    scenario_probabilities: dict[str, float] = field(default_factory=dict)
    duals: dict[str, float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def save(self, folder: Path | str, tag: str = "") -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{self.question}{'_' + tag if tag else ''}"
        self.hourly.to_csv(folder / f"{stem}_hourly.csv", index_label="hour")
        with open(folder / f"{stem}_summary.txt", "w", encoding="utf-8") as f:
            f.write(f"status    : {self.status}\nobjective : {self.objective:.4f} DKK\n")
            if self.status == "TIME_LIMIT":
                f.write("Solution: best feasible incumbent at the time limit.\n")
            for key, value in self.meta.get("solver", {}).items():
                f.write(f"{key}: {value}\n")
            f.write(f"risk      : {self.meta.get('risk', {}).get('formulation', 'risk_neutral')}\n")
            for k, v in self.meta.get("economics", {}).items():
                f.write(f"{k:<32}: {v:.4f} DKK\n")
            for k, v in self.scenario_probabilities.items():
                f.write(f"probability[{k}] : {v:.6f}\n")

    def __str__(self) -> str:
        risk = self.meta.get("risk", {}).get("formulation", "risk_neutral")
        return (
            f"status: {self.status} | objective: {self.objective:.2f} DKK | risk: {risk}\n"
            f"scenarios: {len(self.scenario_results)}"
        )


def _dual(c) -> float:
    """Dual value of a linear (``Pi``) or quadratic (``QCPi``, requires QCPDual=1) constraint."""
    return c.QCPi if isinstance(c, gp.QConstr) else c.Pi


class FlexibleConsumerModel:
    """TODO: Add docstring"""

    def __init__(self, data: InputData, name: str = "flexible_consumer", verbose: bool = False):
        self.data = data
        self.T = range(data.n_hours)
        self.m = gp.Model(name)
        self.m.Params.OutputFlag = 1 if verbose else 0
        self.m.Params.QCPDual = 1          # only relevant if you add a quadratic constraint (none is needed in Assignment 1)
        self.var: dict[str, gp.tupledict | gp.Var] = {}   # decision variables by name
        self.con: dict[str, gp.tupledict | gp.Constr] = {}  # constraints by name (duals read from here)

    # ------------------------------------------------------------------ 2. build
    def build(self) -> "FlexibleConsumerModel":
    
        d, m, T = self.data, self.m, self.T

        # --- Decision variables --------------------------------------------------------
        self.var["load"] = m.addVars(T, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="load")
        self.var["pv"] = m.addVars(T, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="pv")
        self.var["import"] = m.addVars(T, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="import")
        self.var["export"] = m.addVars(T, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="export")

        L, PV, P_imp, P_exp  = self.var["load"], self.var["pv"], self.var["import"], self.var["export"]

        # Effective import and export tariffs (DKK/kWh)
        p_imp = d.energy_price + d.import_tariff
        p_exp = d.energy_price - d.export_tariff
        u_L = d.consumption_utility if d.consumption_utility is not None else 0.0
        c_pv = d.pv_marginal_cost


        # --- Objective ---------------------------------------------------------------
        m.setObjective(gp.quicksum(p_imp[t]*P_imp[t] - p_exp[t]*P_exp[t] + c_pv*PV[t] - u_L*L[t] for t in T), GRB.MINIMIZE)

        # --- Constraints -------------------------------------------------------------
        # 1. Hourly power balance: Load + Export = PV + Import
        self.con["balance"] = m.addConstrs(
            (L[t] + P_exp[t] - PV[t] - P_imp[t] == 0 for t in T), name="balance")

        # 2. Flexible load operational limits, including hourly deviation bounds when provided
        load_min = d.load_lower_kWh if d.load_lower_kWh is not None else np.full(len(T), d.load_min_kWh)
        load_max = d.load_upper_kWh if d.load_upper_kWh is not None else np.full(len(T), d.load_max_kWh)
        self.con["load_min"] = m.addConstrs(
            (load_min[t] - L[t] <= 0 for t in T), name="load_min")
        
        self.con["load_max"] = m.addConstrs(
            (L[t] - load_max[t] <= 0 for t in T), name="load_max")

        if d.min_daily_energy_kWh is not None:
            self.con["min_daily_energy"] = m.addConstr(
                gp.quicksum(L[t] for t in T) >= d.min_daily_energy_kWh,
                name="min_daily_energy",
            )

        # 3. PV operational limits: 0 <= PV_t <= PV_available
        self.con["pv_min"] = m.addConstrs(
            (-PV[t] <= 0 for t in T), name="pv_min")
        
        self.con["pv_max"] = m.addConstrs(
            (PV[t] - d.pv_available[t] <= 0 for t in T), name="pv_max")

        # 4. Non-negativity of grid exchanges
        self.con["import_min"] = m.addConstrs(
            (-P_imp[t] <= 0 for t in T), name="import_min")
        
        self.con["export_min"] = m.addConstrs((-P_exp[t] <= 0 for t in T), name="export_min")

        m.update()
        return self

    # ------------------------------------------------------------------ 3. solve
    def solve(self) -> Results:
        """Optimise and return primal values, objective and dual values."""
        m = self.m
        m.update()
        if m.NumConstrs == 0 and m.NumQConstrs == 0:
            raise NotImplementedError(
                "The model has no constraints: complete FlexibleConsumerModel.build() in src/model.py first."
            )
        m.optimize()
        status = _status_name(m.Status)
        if m.Status != GRB.OPTIMAL:
            raise RuntimeError(f"Optimisation ended with status {status}. Check the model (m.computeIIS() helps for infeasibility).")
        return self._extract_results(status)

    # --------------------------------------------------------------- extraction
    def _extract_results(self, status: str) -> Results:
        d, T = self.data, list(self.T)
        hourly = pd.DataFrame(index=pd.Index(T, name="hour"))
        hourly["price"] = d.energy_price
        hourly["pv_available"] = d.pv_available
        if d.reference_load is not None:
            hourly["reference_load"] = d.reference_load

        # Primal values: every hourly variable family in self.var becomes a column
        for name, v in self.var.items():
            if isinstance(v, gp.tupledict):
                hourly[name] = [v[t].X for t in T]
        scalars = {name: v.X for name, v in self.var.items() if isinstance(v, gp.Var)}

        # Dual values: every constraint family in self.con becomes a 'dual_<name>' column or scalar
        duals: dict[str, float] = {}
        for name, c in self.con.items():
            try:
                if isinstance(c, gp.tupledict):
                    hourly[f"dual_{name}"] = [_dual(c[t]) for t in T]
                else:
                    duals[name] = _dual(c)
            except (AttributeError, gp.GurobiError):
                # No duals available (e.g. model with integer variables)
                pass

        # Implementation of missing parts in question 1e
        p_imp = d.energy_price + d.import_tariff   
        p_exp = d.energy_price - d.export_tariff          
        economics = {
            "procurement_cost": float((p_imp * hourly["import"] - p_exp * hourly["export"]).sum()),
            "pv_cost": float((d.pv_marginal_cost * hourly["pv"]).sum()),
        }
        if d.consumption_utility is not None:
            economics["utility"] = float((d.consumption_utility * hourly["load"]).sum())
            economics["net_utility"] = economics["utility"] - economics["procurement_cost"] - economics["pv_cost"]

        return Results(
            question=d.question,
            status=status,
            objective=self.m.ObjVal,
            hourly=hourly,
            duals=duals,
            meta={"scalar_variables": scalars, "economics": economics},
        )

class DisutilityConsumer(FlexibleConsumerModel):

    def __init__(
        self,
        data: InputData,
        name: str = "disutility_consumer",
        verbose: bool = False,
        contract_type: str = "R",
        contract: ContractData = None
    ):
        super().__init__(data=data, name=name, verbose=verbose)
        self.contract_type = contract_type
        self.contract = contract
    
    def build(self) -> "DisutilityConsumer":
        """Declare decision variables, objective and constraints."""
        super().build()
        d, m, T, con = self.data, self.m, self.T, self.contract

        # Auxiliary variables for linear absolute value decomposition: |L_t - ref_t| = delta_pos + delta_neg
        self.var["delta_pos"] = m.addVars(T, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="delta_pos")
        self.var["delta_neg"] = m.addVars(T, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="delta_neg")

        L = self.var["load"]
        PV = self.var["pv"]
        P_imp = self.var["import"]
        P_exp = self.var["export"]
        delta_pos = self.var["delta_pos"]
        delta_neg = self.var["delta_neg"]

        # Effective import and export tariffs
        p_imp = d.energy_price + d.import_tariff
        p_exp = d.energy_price - d.export_tariff
        c_pv = d.pv_marginal_cost
        c_L = d.linear_disutility if d.linear_disutility is not None else 0.0
        ref_load = d.reference_load if d.reference_load is not None else np.zeros(len(T))

        # --- Objective ---------------------------------------------------------------
        # Minimize total cost: procurement costs + PV costs + linear disutility penalty
        match self.contract_type:
            case "R":
                m.setObjective(
                    gp.quicksum(p_imp[t]*P_imp[t] - p_exp[t]*P_exp[t] + c_pv*PV[t] + c_L*(delta_pos[t] + delta_neg[t]) for t in T), GRB.MINIMIZE)
            case "I":
                betaDSO = con.tariff_discount_ratio
                alphaDSO = con.penalty_DKK_per_kWh
                
                P_iDSO = con.individual_capacity_limit_kW[d.consumer_id]
                
                # Apply the tariff discount (1 - beta) to the grid tariffs
                p_imp_I = d.energy_price + (1 - betaDSO) * d.import_tariff
                p_exp_I = d.energy_price - (1 - betaDSO) * d.export_tariff
                
                # Auxiliary variable for imports exceeding the individual cap
                self.var["exceedance"] = m.addVars(T, lb=0.0, vtype=GRB.CONTINUOUS, name="exceedance")
                exceedance = self.var["exceedance"]
                
                # Link exceedance variable to the import and cap
                self.con["exceedance_def"] = m.addConstrs(
                    (exceedance[t] >= P_imp[t] - P_iDSO[t] for t in T), name="exceedance_def"
                )
                
                m.setObjective(
                    gp.quicksum(
                        p_imp_I[t] * P_imp[t] - p_exp_I[t] * P_exp[t] 
                        + c_pv * PV[t] 
                        + c_L * (delta_pos[t] + delta_neg[t]) 
                        + (alphaDSO - (1 - betaDSO) * d.import_tariff) * exceedance[t]
                        for t in T
                    ), 
                    GRB.MINIMIZE
                )

        # --- Constraints -------------------------------------------------------------
        # Linear deviation link: L_t - reference_load_t = delta_pos_t - delta_neg_t
        self.con["deviation_def"] = m.addConstrs(
            (L[t] - ref_load[t] - (delta_pos[t] - delta_neg[t]) == 0 for t in T), name="deviation_def")

        # Non-negativity of auxiliary deviation variables
        self.con["delta_pos_min"] = m.addConstrs(
            (-delta_pos[t] <= 0 for t in T), name="delta_pos_min")
        
        self.con["delta_neg_min"] = m.addConstrs(
            (-delta_neg[t] <= 0 for t in T), name="delta_neg_min")

        m.update()
        return self

    def _extract_results(self, status: str) -> Results:
        # 1. Get the base results from the parent class
        results = super()._extract_results(status)
        
        # 2. If it's an Individual contract, recalculate the economics correctly
        if self.contract_type == "I" and self.contract:
            hourly = results.hourly
            betaDSO = self.contract.tariff_discount_ratio
            alphaDSO = self.contract.penalty_DKK_per_kWh
            
            # Recalculate discounted tariffs
            # Calculate correct procurement and new penalty costs
            billed_import = hourly["import"] - hourly["exceedance"]
            proc_cost = float((self.data.energy_price * (hourly["import"] - hourly["export"])
                               + (1 - betaDSO) * self.data.import_tariff * billed_import
                               + (1 - betaDSO) * self.data.export_tariff * hourly["export"]).sum())
            pen_cost = float((alphaDSO * hourly["exceedance"]).sum())
            
            # Update the economics dictionary
            results.meta["economics"]["procurement_cost"] = proc_cost
            results.meta["economics"]["penalty_cost"] = pen_cost
            
            # Fix net utility to subtract the correct costs
            if "utility" in results.meta["economics"]:
                results.meta["economics"]["net_utility"] = (
                    results.meta["economics"]["utility"] 
                    - proc_cost 
                    - results.meta["economics"]["pv_cost"] 
                    - pen_cost
                )
                
        return results


class BatteryDisutilityConsumer(DisutilityConsumer):
    """Linear-disutility consumer model with an explicitly configured battery."""

    def _battery_parameters(self) -> tuple[float, float, float, float, float, float, float]:
        d = self.data
        values = {
            "battery_capacity_kWh": d.battery_capacity_kWh,
            "battery_max_charge_kW": d.battery_max_charge_kW,
            "battery_max_discharge_kW": d.battery_max_discharge_kW,
            "battery_charging_efficiency": d.battery_charging_efficiency,
            "battery_discharging_efficiency": d.battery_discharging_efficiency,
            "battery_initial_soc_kWh": d.battery_initial_soc_kWh,
        }
        missing = [name for name, value in values.items() if value is None]
        if missing:
            raise ValueError(
                f"Incomplete battery data for {d.consumer_id!r}; missing: {', '.join(missing)}"
            )

        capacity = values["battery_capacity_kWh"]
        max_charge = values["battery_max_charge_kW"]
        max_discharge = values["battery_max_discharge_kW"]
        charging_efficiency = values["battery_charging_efficiency"]
        discharging_efficiency = values["battery_discharging_efficiency"]
        initial_soc = values["battery_initial_soc_kWh"]
        assert capacity is not None
        assert max_charge is not None
        assert max_discharge is not None
        assert charging_efficiency is not None
        assert discharging_efficiency is not None
        assert initial_soc is not None

        if capacity < 0 or max_charge < 0 or max_discharge < 0:
            raise ValueError(f"Battery capacities and power limits must be non-negative for {d.consumer_id!r}.")
        if not 0 < charging_efficiency <= 1 or not 0 < discharging_efficiency <= 1:
            raise ValueError(f"Battery efficiencies must be in (0, 1] for {d.consumer_id!r}.")
        if not 0 <= initial_soc <= capacity:
            raise ValueError(f"Initial battery state of charge must be within capacity for {d.consumer_id!r}.")
        if d.battery_final_soc_kWh is not None and not 0 <= d.battery_final_soc_kWh <= capacity:
            raise ValueError(f"Final battery state of charge must be within capacity for {d.consumer_id!r}.")

        final_soc = d.battery_final_soc_kWh if d.battery_final_soc_kWh is not None else initial_soc
        return (
            capacity,
            max_charge,
            max_discharge,
            charging_efficiency,
            discharging_efficiency,
            initial_soc,
            final_soc,
        )

    def build(self) -> "BatteryDisutilityConsumer":
        super().build()
        d, m, T = self.data, self.m, self.T
        E_cap, P_ch_max, P_dis_max, eta_ch, eta_dis, E_0, E_final = self._battery_parameters()
        load = self.var["load"]
        pv = self.var["pv"]
        imports = self.var["import"]
        exports = self.var["export"]

        self.var["charge"] = m.addVars(T, lb=0.0, vtype=GRB.CONTINUOUS, name="charge")
        self.var["discharge"] = m.addVars(T, lb=0.0, vtype=GRB.CONTINUOUS, name="discharge")
        self.var["soc"] = m.addVars(T, lb=0.0, ub=E_cap, vtype=GRB.CONTINUOUS, name="soc")
        charge = self.var["charge"]
        discharge = self.var["discharge"]
        soc = self.var["soc"]

        m.remove(list(self.con["balance"].values()))
        self.con["balance"] = m.addConstrs(
            (load[t] + exports[t] + charge[t] - pv[t] - imports[t] - discharge[t] == 0 for t in T),
            name="balance",
        )
        self.con["soc_dynamics"] = m.addConstrs(
            (
                soc[t]
                - (E_0 if t == 0 else soc[t - 1])
                - eta_ch * charge[t]
                + discharge[t] / eta_dis
                == 0
                for t in T
            ),
            name="soc_dynamics",
        )
        self.con["charge_max"] = m.addConstrs(
            (charge[t] <= P_ch_max for t in T), name="charge_max"
        )
        self.con["discharge_max"] = m.addConstrs(
            (discharge[t] <= P_dis_max for t in T), name="discharge_max"
        )
        self.con["soc_end"] = m.addConstr(soc[T[-1]] == E_final, name="soc_end")

        m.update()
        return self


class Community:
    """Community model for independent R/I meters or one joint C / DP meter."""

    def __init__(
        self,
        data: CommunityData,
        contract_type: str = "R",
        verbose: bool = False,
        budget_balance: bool = False,
        individual_rationality: bool = False,
        ir_benchmark: str = "I",
        allow_infeasibility_slack: bool = False,
        slack_penalty: float = 50.0,
        price_discrimination: bool = False,
        use_sos1: bool = False,
        time_limit: float = 60.0,
        mip_gap: float | None = None,
        dp_start: dict[str, float] | None = None,
        scenarios: list[dict] | None = None,
        stochastic_constraints: dict | None = None,
        fixed_prices: dict[str, list[float]] | None = None,
    ):
        """Configure a community formulation.

        For SDP, pass joint appliance scenarios and optionally set
        ``risk_formulation`` (``risk_neutral``, ``cvar``, or ``chance``),
        ``risk_alpha``, ``risk_aversion``, and ``chance_probability`` in
        ``stochastic_constraints``. Enable chance-protected budget balance
        or individual rationality with their corresponding arguments.
        Scenario probabilities are normalized when the model is built.
        ``fixed_prices`` is reserved for evaluating a previously optimized
        SDP policy on a separate scenario sample.
        """
        self.data = data
        self.time_limit = time_limit
        self.contract_type = contract_type.upper()
        self.verbose = verbose
        self.budget_balance = budget_balance
        self.individual_rationality = individual_rationality
        self.ir_benchmark = ir_benchmark.upper()
        self.allow_infeasibility_slack = allow_infeasibility_slack
        self.slack_penalty = slack_penalty
        self.price_discrimination = price_discrimination
        self.use_sos1 = use_sos1
        self.dp_start = dp_start
        self.scenarios = scenarios
        self.fixed_prices = fixed_prices
        self.stochastic_constraints = dict(stochastic_constraints or {})
        allowed_settings = {
            "risk_formulation", "risk_alpha", "risk_aversion", "chance_probability",
            "chance_excess_margin",
        }
        unknown_settings = self.stochastic_constraints.keys() - allowed_settings
        if unknown_settings:
            raise ValueError(f"Unknown stochastic constraint settings: {sorted(unknown_settings)}")
        self.risk_formulation = str(self.stochastic_constraints.get("risk_formulation", "risk_neutral")).lower()
        self.risk_alpha = float(self.stochastic_constraints.get("risk_alpha", 0.95))
        self.risk_aversion = float(self.stochastic_constraints.get("risk_aversion", 1.0))
        self.chance_probability = float(self.stochastic_constraints.get("chance_probability", 0.95))
        margin = self.stochastic_constraints.get("chance_excess_margin")
        self.chance_excess_margin = None if margin is None else float(margin)

        self.consumers: dict[str, DisutilityConsumer | BatteryDisutilityConsumer] = {}
        self.m: gp.Model | None = None
        self.var = {}
        self.con = {}

        # Using a single joint Gurobi model for C, DP, and SDP.
        if self.contract_type in ("C", "DP", "SDP"):
            if self.contract_type == "SDP" and not self.scenarios:
                raise ValueError("SDP requires at least one joint scenario")
            self.m = gp.Model(f"{data.community}_{self.contract_type}")
            self.m.Params.OutputFlag = int(verbose)
            if self.contract_type == "C":
                self.m.Params.Method = 1
                self.m.Params.Threads = 1
            else:
                if mip_gap is None:
                    # DP with the cap only is solved to proven optimality (a few seconds), so that it
                    # reproduces C exactly (Question 2, step 3). The variants with BB or IR stop at
                    # 0.1 % or at the time limit, whichever comes first.
                    cap_only = self.contract_type == "DP" and not budget_balance and not individual_rationality
                    mip_gap = 0.0 if cap_only else 1e-3
                self.m.Params.TimeLimit = time_limit
                self.m.Params.MIPGap = mip_gap
                self.m.Params.MIPFocus = 1  # prioritize finding feasible incumbents quickly
            return

        # Independent member models for "R" and "I"
        for member in data.members:
            if member.consumer_id in self.consumers:
                raise ValueError(f"Duplicate community member id: {member.consumer_id!r}")
            consumer_class = BatteryDisutilityConsumer if member.has_battery else DisutilityConsumer
            self.consumers[member.consumer_id] = consumer_class(
                data=member,
                name=f"{data.community}_{member.consumer_id}",
                verbose=verbose,
                contract_type=contract_type,
                contract=data.contract,
            )

    def _compute_benchmark_costs(self) -> dict[str, float]:
        """Solve standalone benchmark (R or I) to obtain C_i^{bench} for Individual Rationality."""
        bench_type = self.ir_benchmark if self.ir_benchmark in ("R", "I") else "I"
        bench_comm = Community(data=self.data, contract_type=bench_type, verbose=False)
        bench_comm.build()
        bench_res = bench_comm.solve()
        return {cid: float(res.objective) for cid, res in bench_res.items()}

    def _add_complementarity(
        self,
        primal_slack: gp.LinExpr | gp.Var,
        dual_var: gp.Var,
        M_primal: float,
        M_dual: float,
        name: str,
    ) -> gp.Var | None:
        """Enforce 0 <= primal_slack _|_ dual_var >= 0 via big-M binary or SOS1."""
        m = self.m
        assert m is not None
        if self.use_sos1:
            s = m.addVar(lb=0.0, name=f"slack_{name}")
            m.addConstr(s == primal_slack, name=f"slack_def_{name}")
            m.addSOS(GRB.SOS_TYPE1, [s, dual_var])
            return None
        u = m.addVar(vtype=GRB.BINARY, name=f"u_{name}")
        m.addConstr(primal_slack <= M_primal * (1 - u), name=f"comp_p_{name}")
        m.addConstr(dual_var <= M_dual * u, name=f"comp_d_{name}")
        return u

    def _normalize_scenarios(self) -> list[tuple[str, float, CommunityData]]:
        """Adapt scenarios and normalize their finite, nonnegative probabilities."""
        if not self.scenarios:
            raise ValueError("SDP requires at least one joint scenario")

        normalized = []
        supplied = []

        for i, scenario in enumerate(self.scenarios):
            if not isinstance(scenario, dict):
                raise TypeError(f"scenario {i} must be a dictionary")
            probability = scenario.get("probability")
            supplied.append(1.0 if probability is None else float(probability))

        if any(not np.isfinite(p) or p < 0 for p in supplied):
            raise ValueError("scenario probabilities must be finite and nonnegative")
        total = float(sum(supplied))

        if total <= 0:
            raise ValueError("scenario probabilities must have a positive sum")

        for i, (scenario, probability) in enumerate(zip(self.scenarios, supplied)):
            sid = str(scenario.get("id", i))
            if any(existing_sid == sid for existing_sid, _, _ in normalized):
                raise ValueError(f"duplicate scenario id: {sid!r}")
            scenario_data = apply_scenario_to_community(self.data, scenario)
            normalized.append((sid, probability / total, scenario_data))

        return normalized

    def _add_follower_kkt(
        self,
        sid: str,
        member: InputData,
        v: dict,
        x_i,
        T,
        M_dual: float,
    ):
        """Build the DP follower KKT system, using a scenario prefix for SDP."""
        m = self.m
        assert m is not None
        cid = member.consumer_id
        if member.linear_disutility is None:
            raise ValueError(f"SDP requires linear_disutility for member {cid}")

        c_L = float(member.linear_disutility)
        c_pv = float(member.pv_marginal_cost)

        L_min = member.load_lower_kWh
        L_max = member.load_upper_kWh
        L_ref = member.reference_load

        E_min = float(member.min_daily_energy_kWh)
        d_max = float(member.max_hourly_deviation_kWh or member.load_max_kWh)
        tag = f"{sid}_{cid}" if sid else cid

        mu_delta = m.addVars(T, lb=-c_L, ub=c_L, name=f"mu_delta_{tag}")
        mu_minus = m.addVars(T, lb=0.0, ub=M_dual, name=f"mu_minus_{tag}")
        mu_plus = m.addVars(T, lb=0.0, ub=M_dual, name=f"mu_plus_{tag}")
        mu_E = m.addVar(lb=0.0, ub=M_dual, name=f"mu_E_{tag}")
        omega_plus = m.addVars(T, lb=0.0, ub=2.0 * c_L, name=f"omega_plus_{tag}")
        omega_minus = m.addVars(T, lb=0.0, ub=2.0 * c_L, name=f"omega_minus_{tag}")

        m.addConstrs((x_i[t] + mu_delta[t] - mu_minus[t] + mu_plus[t] - mu_E == 0.0 for t in T), name=f"stat_load_{tag}")
        m.addConstrs((c_L - mu_delta[t] - omega_plus[t] == 0.0 for t in T), name=f"stat_dpos_{tag}")
        m.addConstrs((c_L + mu_delta[t] - omega_minus[t] == 0.0 for t in T), name=f"stat_dneg_{tag}")

        M_E = float(np.sum(L_max) - E_min)
        self._add_complementarity(gp.quicksum(v["load"][t] for t in T) - E_min, mu_E, M_E, M_dual, f"Emin_{tag}")

        for t in T:
            span_L = float(L_max[t] - L_min[t])
            u_lmin = self._add_complementarity(v["load"][t] - float(L_min[t]), mu_minus[t], span_L, M_dual, f"Lmin_{tag}_{t}")
            u_lmax = self._add_complementarity(float(L_max[t]) - v["load"][t], mu_plus[t], span_L, M_dual, f"Lmax_{tag}_{t}")
            if u_lmin is not None and u_lmax is not None and span_L > 1e-6:
                m.addConstr(u_lmin + u_lmax <= 1, name=f"mutex_L_{tag}_{t}")
            u_dpos = self._add_complementarity(v["delta_pos"][t], omega_plus[t], d_max, 2.0 * c_L, f"dpos_{tag}_{t}")
            u_dneg = self._add_complementarity(v["delta_neg"][t], omega_minus[t], d_max, 2.0 * c_L, f"dneg_{tag}_{t}")
            if u_dpos is not None and u_dneg is not None:
                m.addConstr(u_dpos + u_dneg >= 1, name=f"mutex_delta_{tag}_{t}")

        pv_dual_term = gp.LinExpr()
        if member.has_pv:
            nu_minus, nu_plus = {}, {}
            for t in T:
                pv_avail = float(member.pv_available[t])
                if pv_avail > 1e-6:
                    nu_minus[t] = m.addVar(lb=0.0, ub=M_dual, name=f"nu_minus_{tag}_{t}")
                    nu_plus[t] = m.addVar(lb=0.0, ub=M_dual, name=f"nu_plus_{tag}_{t}")
                    m.addConstr(c_pv - x_i[t] - nu_minus[t] + nu_plus[t] == 0.0, name=f"stat_pv_{tag}_{t}")
                    u_pvmin = self._add_complementarity(v["pv"][t], nu_minus[t], pv_avail, M_dual, f"pvmin_{tag}_{t}")
                    u_pvmax = self._add_complementarity(pv_avail - v["pv"][t], nu_plus[t], pv_avail, M_dual, f"pvmax_{tag}_{t}")
                    if u_pvmin is not None and u_pvmax is not None:
                        m.addConstr(u_pvmin + u_pvmax <= 1, name=f"mutex_pv_{tag}_{t}")
                    pv_dual_term += pv_avail * nu_plus[t]

        g_i = (
            gp.quicksum(-float(L_ref[t]) * mu_delta[t] + float(L_min[t]) * mu_minus[t] - float(L_max[t]) * mu_plus[t] for t in T)
            - pv_dual_term + E_min * mu_E
        )

        if member.has_battery:
            E_cap = float(member.battery_capacity_kWh)
            P_ch = float(member.battery_max_charge_kW)
            P_dis = float(member.battery_max_discharge_kW)
            eta_ch = float(member.battery_charging_efficiency)
            eta_dis = float(member.battery_discharging_efficiency)
            E_0 = float(member.battery_initial_soc_kWh)

            xi = m.addVars(T, lb=-M_dual, ub=M_dual, name=f"xi_{tag}")
            xi_end = m.addVar(lb=-M_dual, ub=M_dual, name=f"xi_end_{tag}")
            phi_ch_min = m.addVars(T, lb=0.0, ub=M_dual, name=f"phi_ch_min_{tag}")
            phi_ch_max = m.addVars(T, lb=0.0, ub=M_dual, name=f"phi_ch_max_{tag}")
            phi_dis_min = m.addVars(T, lb=0.0, ub=M_dual, name=f"phi_dis_min_{tag}")
            phi_dis_max = m.addVars(T, lb=0.0, ub=M_dual, name=f"phi_dis_max_{tag}")
            psi_min = m.addVars(T, lb=0.0, ub=M_dual, name=f"psi_min_{tag}")
            psi_max = m.addVars(T, lb=0.0, ub=M_dual, name=f"psi_max_{tag}")
            last_t = member.n_hours - 1

            m.addConstr(psi_min[last_t] == 0.0, name=f"psi_min_end_{tag}")
            m.addConstr(psi_max[last_t] == 0.0, name=f"psi_max_end_{tag}")
            m.addConstrs((x_i[t] - eta_ch * xi[t] - phi_ch_min[t] + phi_ch_max[t] == 0.0 for t in T), name=f"stat_ch_{tag}")
            m.addConstrs((-x_i[t] + (1.0 / eta_dis) * xi[t] - phi_dis_min[t] + phi_dis_max[t] == 0.0 for t in T), name=f"stat_dis_{tag}")

            for t in T:
                if t < last_t:
                    m.addConstr(xi[t] - xi[t + 1] - psi_min[t] + psi_max[t] == 0.0, name=f"stat_soc_{tag}_{t}")
                else:
                    m.addConstr(xi[t] + xi_end - psi_min[t] + psi_max[t] == 0.0, name=f"stat_soc_{tag}_{t}")
                u_chmin = self._add_complementarity(v["charge"][t], phi_ch_min[t], P_ch, M_dual, f"chmin_{tag}_{t}")
                u_chmax = self._add_complementarity(P_ch - v["charge"][t], phi_ch_max[t], P_ch, M_dual, f"chmax_{tag}_{t}")
                u_dismin = self._add_complementarity(v["discharge"][t], phi_dis_min[t], P_dis, M_dual, f"dismin_{tag}_{t}")
                u_dismax = self._add_complementarity(P_dis - v["discharge"][t], phi_dis_max[t], P_dis, M_dual, f"dismax_{tag}_{t}")
                if u_chmin is not None and u_chmax is not None:
                    m.addConstr(u_chmin + u_chmax <= 1, name=f"mutex_ch_{tag}_{t}")
                if u_dismin is not None and u_dismax is not None:
                    m.addConstr(u_dismin + u_dismax <= 1, name=f"mutex_dis_{tag}_{t}")
                if t < last_t:
                    u_socmin = self._add_complementarity(v["soc"][t], psi_min[t], E_cap, M_dual, f"socmin_{tag}_{t}")
                    u_socmax = self._add_complementarity(E_cap - v["soc"][t], psi_max[t], E_cap, M_dual, f"socmax_{tag}_{t}")
                    if u_socmin is not None and u_socmax is not None:
                        m.addConstr(u_socmin + u_socmax <= 1, name=f"mutex_soc_{tag}_{t}")

            g_i -= E_0 * (xi[0] + xi_end) + gp.quicksum(
                P_ch * phi_ch_max[t] + P_dis * phi_dis_max[t] + E_cap * psi_max[t] for t in T
            )

        private_cost = c_pv * gp.quicksum(v["pv"][t] for t in T) + c_L * gp.quicksum(v["delta_pos"][t] + v["delta_neg"][t] for t in T)
        duals = {"mu_E": mu_E, "mu_delta": mu_delta, "mu_minus": mu_minus, "mu_plus": mu_plus}
        return g_i, private_cost, duals

    def _build_stochastic_dp(self) -> "Community":
        """Build the risk-neutral or risk-adjusted extensive-form SDP model."""
        if self.m is None:
            raise RuntimeError("SDP model was not initialized")
        # Reject invalid risk settings before adding solver variables or constraints.
        if not 0.0 <= self.risk_alpha < 1.0:
            raise ValueError("risk_alpha must be in [0, 1)")
        if not 0.0 <= self.risk_aversion <= 1.0:
            raise ValueError("risk_aversion must be in [0, 1]")
        if not 0.0 <= self.chance_probability <= 1.0:
            raise ValueError("chance_probability must be in [0, 1]")
        if self.risk_formulation not in ("risk_neutral", "cvar", "chance"):
            raise ValueError("risk formulation must be risk_neutral, cvar, or chance")
        margin = self.chance_excess_margin
        if margin is not None and (not np.isfinite(margin) or margin < 0):
            raise ValueError("chance_excess_margin must be finite and nonnegative")
        chance_excess = self.risk_formulation == "chance" and margin is not None
        chance_settlement = self.risk_formulation == "chance" and not chance_excess
        if chance_settlement and not (self.budget_balance or self.individual_rationality):
            raise ValueError("chance risk requires an excess margin or settlement constraints")

        normalized = self._normalize_scenarios()
        m = self.m
        T = range(self.data.members[0].n_hours)
        # Validate fixed policy vectors before using them to bound prices; this
        # makes out-of-sample evaluation use the trained decision unchanged.
        fixed_prices = None
        if self.fixed_prices is not None:
            expected_keys = set(self.data.member_ids) if self.price_discrimination else {"community"}
            if set(self.fixed_prices) != expected_keys:
                raise ValueError(f"fixed_prices keys must be {sorted(expected_keys)}")
            fixed_prices = {}
            for key, price_vector in self.fixed_prices.items():
                values = np.asarray(price_vector, dtype=float)
                if values.shape != (len(T),) or not np.isfinite(values).all() or (values < 0).any():
                    raise ValueError(f"fixed price vector {key!r} must contain {len(T)} finite, nonnegative hourly values")
                fixed_prices[key] = values

        max_p = max(float(np.max(ds.members[0].energy_price) + ds.contract.penalty_DKK_per_kWh) for _, _, ds in normalized)
        if fixed_prices:
            max_p = max(max_p, max(float(np.max(prices)) for prices in fixed_prices.values()))
        min_p = 0.0
        if any(member.linear_disutility is None for _, _, ds in normalized for member in ds.members):
            raise ValueError("SDP requires linear_disutility for every member in every scenario")
        max_cL = max(float(member.linear_disutility) for _, _, ds in normalized for member in ds.members)
        M_dual = max_p + 2.0 * max_cL + 2.0

        # Only the manager's price is first-stage; it is shared by every scenario.
        x_uniform = m.addVars(T, lb=min_p, ub=max_p, name="internal_price")
        self.var = {"internal_price": x_uniform, "scenarios": {}}
        if self.price_discrimination:
            x_member = {
                member.consumer_id: m.addVars(T, lb=min_p, ub=max_p, name=f"internal_price_{member.consumer_id}")
                for member in self.data.members
            }
            self.var["member_internal_price"] = x_member
        else:
            x_member = {member.consumer_id: x_uniform for member in self.data.members}

        fixed_response = (
            fixed_prices is not None
            and self.risk_formulation == "risk_neutral"
            and not self.budget_balance and not self.individual_rationality
            and all(
                (1 - ds.contract.tariff_discount_ratio)
                * (ds.members[0].import_tariff + ds.members[0].export_tariff) >= 0
                for _, _, ds in normalized
            )
        )
        self.fixed_response_objective = gp.LinExpr() if fixed_response else None

        # Pin the in-sample decision during out-of-sample evaluation; no price
        # variables remain free, while scenario response/KKT recourse is rebuilt.
        if fixed_prices is not None:
            for key, values in fixed_prices.items():
                if (values < min_p).any() or (values > max_p).any():
                    raise ValueError(f"fixed price vector {key!r} is outside the SDP price bounds")
                price_vars = x_member[key] if self.price_discrimination else x_uniform
                m.addConstrs(
                    (price_vars[t] == float(values[t]) for t in T),
                    name=f"fixed_internal_price_{key}",
                )

        scenario_data = {}
        meter_costs = {}
        private_costs = {}
        dual_objs = {}
        member_priv_costs = {}
        probability_by_sid = {sid: probability for sid, probability, _ in normalized}

        # Each scenario gets independent follower, meter, and settlement recourse.
        for sid, probability, ds in normalized:
            contract = ds.contract
            beta = contract.tariff_discount_ratio
            alpha = contract.penalty_DKK_per_kWh
            first = ds.members[0]
            discounted_import = (1 - beta) * first.import_tariff
            discounted_export = (1 - beta) * first.export_tariff
            if contract.export_capacity_limit_kW is not None:
                raise ValueError("SDP does not support an export capacity limit")
            if alpha < discounted_import:
                raise ValueError("SDP requires alpha to be at least the discounted import tariff")

            members = {}
            private_cost = gp.LinExpr()
            for member in ds.members:
                if member.quadratic_disutility not in (None, 0) or member.consumption_utility not in (None, 0):
                    raise ValueError("SDP supports the supplied linear-disutility load only")
                cid = member.consumer_id
                values = {
                    "load": m.addVars(T, lb={t: float(member.load_lower_kWh[t]) for t in T}, ub={t: float(member.load_upper_kWh[t]) for t in T}, name=f"load_{sid}_{cid}"),
                    "pv": m.addVars(T, lb=0.0, ub={t: float(member.pv_available[t]) for t in T}, name=f"pv_{sid}_{cid}"),
                    "delta_pos": m.addVars(T, lb=0.0, name=f"delta_pos_{sid}_{cid}"),
                    "delta_neg": m.addVars(T, lb=0.0, name=f"delta_neg_{sid}_{cid}"),
                }
                m.addConstrs((values["load"][t] - float(member.reference_load[t]) == values["delta_pos"][t] - values["delta_neg"][t] for t in T), name=f"deviation_{sid}_{cid}")
                m.addConstr(gp.quicksum(values["load"][t] for t in T) >= float(member.min_daily_energy_kWh), name=f"min_daily_energy_{sid}_{cid}")

                if member.has_battery:
                    values["charge"] = m.addVars(T, lb=0.0, ub=float(member.battery_max_charge_kW), name=f"charge_{sid}_{cid}")
                    values["discharge"] = m.addVars(T, lb=0.0, ub=float(member.battery_max_discharge_kW), name=f"discharge_{sid}_{cid}")
                    values["soc"] = m.addVars(T, lb=0.0, ub=float(member.battery_capacity_kWh), name=f"soc_{sid}_{cid}")
                    for t in T:
                        previous = float(member.battery_initial_soc_kWh) if t == 0 else values["soc"][t - 1]
                        m.addConstr(values["soc"][t] == previous + float(member.battery_charging_efficiency) * values["charge"][t] - values["discharge"][t] / float(member.battery_discharging_efficiency), name=f"soc_balance_{sid}_{cid}_{t}")
                    m.addConstr(values["soc"][member.n_hours - 1] == float(member.battery_initial_soc_kWh), name=f"soc_terminal_{sid}_{cid}")

                members[cid] = values
                private_cost += float(member.pv_marginal_cost) * gp.quicksum(values["pv"][t] for t in T)
                private_cost += float(member.linear_disutility) * gp.quicksum(values["delta_pos"][t] + values["delta_neg"][t] for t in T)

            imp = m.addVars(T, lb=0.0, name=f"community_import_{sid}")
            exp = m.addVars(T, lb=0.0, name=f"community_export_{sid}")
            excess = m.addVars(T, lb=0.0, name=f"community_excess_{sid}")
            if not fixed_response:
                import_mode = m.addVars(T, vtype=GRB.BINARY, name=f"import_mode_{sid}")
                over_capacity = m.addVars(T, vtype=GRB.BINARY, name=f"over_capacity_{sid}")

            def net(member, t):
                v = members[member.consumer_id]
                expr = v["load"][t] - v["pv"][t]
                if member.has_battery:
                    expr += v["charge"][t] - v["discharge"][t]
                return expr

            m.addConstrs(
                (imp[t] - exp[t] == gp.quicksum(net(member, t) for member in ds.members) for t in T),
                name=f"community_balance_{sid}",
            )
            for t in T:
                capacity = float(contract.capacity_limit_kW[t])
                if fixed_response:
                    # The cost-minimizing tie break prices the convex meter bill.
                    m.addConstr(excess[t] >= imp[t] - capacity)
                    m.addConstr(excess[t] <= imp[t])
                    continue
                m.addGenConstrIndicator(
                    import_mode[t], True, exp[t], GRB.EQUAL, 0.0,
                    name=f"meter_import_only_{sid}_{t}",
                )
                m.addGenConstrIndicator(
                    import_mode[t], False, imp[t], GRB.EQUAL, 0.0,
                    name=f"meter_export_only_{sid}_{t}",
                )
                m.addGenConstrIndicator(
                    over_capacity[t], True, imp[t], GRB.GREATER_EQUAL, capacity,
                    name=f"meter_over_capacity_{sid}_{t}",
                )
                m.addGenConstrIndicator(
                    over_capacity[t], True, excess[t] - imp[t], GRB.EQUAL, -capacity,
                    name=f"meter_exact_excess_{sid}_{t}",
                )
                m.addGenConstrIndicator(
                    over_capacity[t], False, imp[t], GRB.LESS_EQUAL, capacity,
                    name=f"meter_within_capacity_{sid}_{t}",
                )
                m.addGenConstrIndicator(
                    over_capacity[t], False, excess[t], GRB.EQUAL, 0.0,
                    name=f"meter_zero_excess_{sid}_{t}",
                )

            meter_cost = gp.quicksum(
                float(first.energy_price[t]) * (imp[t] - exp[t])
                + discounted_import * imp[t] + discounted_export * exp[t]
                + (alpha - discounted_import) * excess[t]
                for t in T
            )

            dual_objs[sid] = {}
            member_priv_costs[sid] = {}
            if fixed_response:
                self.fixed_response_objective += private_cost + gp.quicksum(
                    float(fixed_prices[member.consumer_id if self.price_discrimination else "community"][t])
                    * net(member, t)
                    for member in ds.members for t in T
                )
            else:
                for member in ds.members:
                    cid = member.consumer_id
                    g_i, priv_cost, _ = self._add_follower_kkt(sid, member, members[cid], x_member[cid], T, M_dual)
                    dual_objs[sid][cid] = g_i
                    member_priv_costs[sid][cid] = priv_cost

            scenario_data[sid] = ds
            meter_costs[sid] = meter_cost
            private_costs[sid] = private_cost
            self.var["scenarios"][sid] = {
                "probability": probability,
                "members": members,
                "import": imp,
                "export": exp,
                "excess": excess,
            }
            if not fixed_response:
                self.var["scenarios"][sid].update(
                    import_mode=import_mode, over_capacity=over_capacity,
                )

        expected_meter = gp.LinExpr()
        expected_private = gp.LinExpr()
        for sid, probability, _ in normalized:
            expected_meter += probability * meter_costs[sid]
            expected_private += probability * private_costs[sid]
        expected_cost = expected_meter + expected_private

        if chance_excess:
            within_margin = m.addVars(probability_by_sid, vtype=GRB.BINARY, name="excess_within_margin")
            for sid, _, _ in normalized:
                for t in T:
                    m.addGenConstrIndicator(
                        within_margin[sid], True, self.var["scenarios"][sid]["excess"][t],
                        GRB.LESS_EQUAL, margin, name=f"chance_excess_{sid}_{t}",
                    )
            m.addConstr(
                gp.quicksum(probability_by_sid[sid] * within_margin[sid] for sid in probability_by_sid)
                >= self.chance_probability,
                name="chance_excess_probability",
            )

        # Expected budget balance and individual rationality structural constraints.
        if self.budget_balance:
            if chance_settlement:
                z = m.addVars([sid for sid, _, _ in normalized], vtype=GRB.BINARY, name="bb_satisfied")
                for sid, probability, ds in normalized:
                    payments = gp.quicksum(dual_objs[sid][cid] - member_priv_costs[sid][cid] for cid in ds.member_ids)
                    m.addGenConstrIndicator(
                        z[sid], True, meter_costs[sid] - payments, GRB.EQUAL, 0.0,
                        name=f"chance_budget_balance_{sid}",
                    )
                m.addConstr(
                    gp.quicksum(probability_by_sid[sid] * z[sid] for sid, _, _ in normalized)
                    >= self.chance_probability,
                    name="chance_budget_probability",
                )
            else:
                expected_payments = gp.LinExpr()
                for sid, probability, ds in normalized:
                    expected_payments += probability * gp.quicksum(dual_objs[sid][cid] - member_priv_costs[sid][cid] for cid in ds.member_ids)
                m.addConstr(expected_payments == expected_meter, name="expected_budget_balance")

        if self.individual_rationality:
            benchmarks = {}
            for sid, _, ds in normalized:
                bench_comm = Community(data=ds, contract_type=(self.ir_benchmark if self.ir_benchmark in ("R", "I") else "I"), verbose=False)
                bench_comm.build()
                bench_res = bench_comm.solve()
                benchmarks[sid] = {cid: float(res.objective) for cid, res in bench_res.items()}
            if chance_settlement:
                for cid in self.data.member_ids:
                    z_ir = m.addVars([sid for sid, _, _ in normalized], vtype=GRB.BINARY, name=f"ir_satisfied_{cid}")
                    for sid, probability, ds in normalized:
                        violation = dual_objs[sid][cid] - benchmarks[sid][cid]
                        m.addGenConstrIndicator(
                            z_ir[sid], True, violation, GRB.LESS_EQUAL, 0.0,
                            name=f"chance_ir_{sid}_{cid}",
                        )
                    m.addConstr(
                        gp.quicksum(probability_by_sid[sid] * z_ir[sid] for sid, _, _ in normalized)
                        >= self.chance_probability,
                        name=f"chance_ir_probability_{cid}",
                    )
            else:
                for cid in self.data.member_ids:
                    expected_ir = gp.LinExpr()
                    for sid, probability, ds in normalized:
                        expected_ir += probability * (dual_objs[sid][cid] - benchmarks[sid][cid])
                    m.addConstr(expected_ir <= 0.0, name=f"expected_ir_{cid}")

        # CVaR regularizes expected cost against the upper tail of total social cost.
        objective = expected_cost
        if self.risk_formulation == "cvar":
            eta = m.addVar(lb=-GRB.INFINITY, name="cvar_threshold")
            z = m.addVars([sid for sid, _, _ in normalized], lb=0.0, name="cvar_excess")
            for sid, probability, ds in normalized:
                scenario_cost = meter_costs[sid] + private_costs[sid]
                m.addConstr(z[sid] >= scenario_cost - eta, name=f"cvar_excess_{sid}")
            cvar = eta + gp.quicksum(dict((s, p) for s, p, _ in normalized)[sid] * z[sid] for sid, _, _ in normalized) / (1.0 - self.risk_alpha)
            objective = (1.0 - self.risk_aversion) * expected_cost + self.risk_aversion * cvar
            self.var["cvar_threshold"] = eta
            self.var["cvar_excess"] = z

        m.setObjective(objective, GRB.MINIMIZE)
        m.update()
        self.scenario_data = scenario_data
        self.scenario_probabilities = dict((sid, p) for sid, p, _ in normalized)
        self.meter_costs = meter_costs
        self.private_costs = private_costs
        self.dual_objs = dual_objs
        self.member_priv_costs = member_priv_costs
        return self

    def build(self) -> "Community":
        """Build independent member models or the joint community model."""
        if self.contract_type == "SDP":
            return self._build_stochastic_dp()
        if self.contract_type not in ("C", "DP"):
            for consumer in self.consumers.values():
                consumer.build()
            return self

        if self.m is None:
            raise RuntimeError(f"Community {self.contract_type} model was not initialized.")
        d, m, T = self.data, self.m, range(self.data.members[0].n_hours)
        contract, first = d.contract, d.members[0]

        # Contract parameters
        beta = contract.tariff_discount_ratio
        alpha = contract.penalty_DKK_per_kWh
        discounted_import = (1 - beta) * first.import_tariff
        discounted_export = (1 - beta) * first.export_tariff

        if contract.export_capacity_limit_kW is not None:
            raise ValueError(f"Formulation {self.contract_type} does not support an export capacity limit.")
        if alpha < discounted_import:
            raise ValueError(f"{self.contract_type} requires alpha to be at least the discounted import tariff.")

        # --- 1. Shared Primal Variables & Feasibility Constraints (Common to C and DP) ---
        members = {}
        member_constrs = {}
        private_cost = gp.LinExpr()

        for member in d.members:
            if member.quadratic_disutility not in (None, 0) or member.consumption_utility not in (None, 0):
                raise ValueError(f"{self.contract_type} supports the supplied linear-disutility load only.")
            cid = member.consumer_id

            values = {
                "load": m.addVars(
                    T,
                    lb={t: float(member.load_lower_kWh[t]) for t in T},
                    ub={t: float(member.load_upper_kWh[t]) for t in T},
                    name=f"load_{cid}",
                ),
                "pv": m.addVars(
                    T,
                    lb=0.0,
                    ub={t: float(member.pv_available[t]) for t in T},
                    name=f"pv_{cid}",
                ),
                "delta_pos": m.addVars(T, lb=0.0, name=f"delta_pos_{cid}"),
                "delta_neg": m.addVars(T, lb=0.0, name=f"delta_neg_{cid}"),
            }

            c_dev = m.addConstrs(
                (
                    values["load"][t] - float(member.reference_load[t])
                    == values["delta_pos"][t] - values["delta_neg"][t]
                    for t in T
                ),
                name=f"deviation_{cid}",
            )
            c_energy = m.addConstr(
                gp.quicksum(values["load"][t] for t in T) >= float(member.min_daily_energy_kWh),
                name=f"min_daily_energy_{cid}",
            )
            member_constrs[cid] = {"deviation": c_dev, "min_daily_energy": c_energy}

            if member.has_battery:
                values["charge"] = m.addVars(T, lb=0.0, ub=float(member.battery_max_charge_kW), name=f"charge_{cid}")
                values["discharge"] = m.addVars(
                    T, lb=0.0, ub=float(member.battery_max_discharge_kW), name=f"discharge_{cid}"
                )
                values["soc"] = m.addVars(T, lb=0.0, ub=float(member.battery_capacity_kWh), name=f"soc_{cid}")
                soc_con = {}
                for t in T:
                    previous = float(member.battery_initial_soc_kWh) if t == 0 else values["soc"][t - 1]
                    soc_con[t] = m.addConstr(
                        values["soc"][t]
                        == previous
                        + float(member.battery_charging_efficiency) * values["charge"][t]
                        - values["discharge"][t] / float(member.battery_discharging_efficiency),
                        name=f"soc_balance_{cid}_{t}",
                    )
                c_soc_end = m.addConstr(
                    values["soc"][member.n_hours - 1] == float(member.battery_initial_soc_kWh),
                    name=f"soc_terminal_{cid}",
                )
                member_constrs[cid]["soc_balance"] = soc_con
                member_constrs[cid]["soc_terminal"] = c_soc_end

            members[cid] = values
            private_cost += float(member.pv_marginal_cost) * gp.quicksum(values["pv"][t] for t in T)
            private_cost += float(member.linear_disutility) * gp.quicksum(
                values["delta_pos"][t] + values["delta_neg"][t] for t in T
            )

        imp = m.addVars(T, lb=0.0, name="community_import")
        exp = m.addVars(T, lb=0.0, name="community_export")
        excess = m.addVars(T, lb=0.0, name="community_excess")
        self.var = {"members": members, "import": imp, "export": exp, "excess": excess}
        self.con["members"] = member_constrs

        def net(member, t):
            v = members[member.consumer_id]
            expr = v["load"][t] - v["pv"][t]
            if member.has_battery:
                expr += v["charge"][t] - v["discharge"][t]
            return expr

        self.con["balance"] = m.addConstrs(
            (imp[t] - exp[t] == gp.quicksum(net(member, t) for member in d.members) for t in T),
            name="community_balance",
        )
        self.con["capacity"] = m.addConstrs(
            (imp[t] - excess[t] <= float(contract.capacity_limit_kW[t]) for t in T),
            name="community_capacity",
        )
        self.con["excess_import"] = m.addConstrs(
            (excess[t] <= imp[t] for t in T),
            name="community_excess_import",
        )

        meter_cost = gp.quicksum(
            float(first.energy_price[t]) * (imp[t] - exp[t])
            + discounted_import * imp[t]
            + discounted_export * exp[t]
            + (alpha - discounted_import) * excess[t]
            for t in T
        )

        # If formulation is "C", set objective and return immediately
        if self.contract_type == "C":
            m.setObjective(meter_cost + private_cost, GRB.MINIMIZE)
            m.update()
            return self

        # --- 2. Additional Upper/Lower-Level KKT & Settlement Structure for "DP" ---
        # Tight physical bounds on internal price and dual multipliers
        max_p = float(np.max(first.energy_price) + alpha)
        min_p = 0.0
        max_cL = max(float(m_i.linear_disutility) for m_i in d.members)
        M_dual = max_p + 2.0 * max_cL + 2.0

        # Internal price variable x_t
        x_uniform = m.addVars(T, lb=min_p, ub=max_p, name="internal_price")
        self.var["internal_price"] = x_uniform
        if self.price_discrimination:
            x_member = {
                member.consumer_id: m.addVars(
                    T, lb=min_p, ub=max_p, name=f"internal_price_{member.consumer_id}"
                )
                for member in d.members
            }
            self.var["member_internal_price"] = x_member
        else:
            x_member = {member.consumer_id: x_uniform for member in d.members}

        dual_objs = {}
        member_priv_costs = {}
        duals_dict = {}

        # Reuse the exact follower derivation; an empty prefix keeps all legacy DP names.
        for member in d.members:
            cid = member.consumer_id
            dual_objs[cid], member_priv_costs[cid], duals_dict[cid] = self._add_follower_kkt(
                "", member, members[cid], x_member[cid], T, M_dual
            )

        self.var["follower_duals"] = duals_dict
        self.dual_objs = dual_objs
        self.member_priv_costs = member_priv_costs

        # --- 3. Parameterized Settlement Constraints (Budget Balance & Individual Rationality) ---
        slack_penalty_expr = gp.LinExpr()

        if self.budget_balance:
            total_member_payments = gp.quicksum(
                dual_objs[m_i.consumer_id] - member_priv_costs[m_i.consumer_id] for m_i in d.members
            )
            if self.allow_infeasibility_slack:
                # Two-sided: BB is an equality (payments collected = costs at the meter), so both a
                # deficit (collected < cost) and a surplus (collected > cost) are violations and are
                # penalized with the same weight as IR. A one-sided slack would let the manager keep
                # any surplus for free, which is weak budget balance, not the requirement.
                sigma_bb_def = m.addVar(lb=0.0, name="slack_BB_deficit")
                sigma_bb_sur = m.addVar(lb=0.0, name="slack_BB_surplus")
                self.var["slack_BB_deficit"] = sigma_bb_def
                self.var["slack_BB_surplus"] = sigma_bb_sur
                self.con["budget_balance"] = m.addConstr(
                    meter_cost - total_member_payments == sigma_bb_def - sigma_bb_sur,
                    name="budget_balance",
                )
                slack_penalty_expr += self.slack_penalty * (sigma_bb_def + sigma_bb_sur)
            else:
                self.con["budget_balance"] = m.addConstr(
                    total_member_payments == meter_cost, name="budget_balance"
                )

        if self.individual_rationality:
            bench_costs = self._compute_benchmark_costs()
            self.benchmark_costs = bench_costs
            if self.allow_infeasibility_slack:
                sigma_ir = m.addVars(d.member_ids, lb=0.0, name="slack_IR")
                self.var["slack_IR"] = sigma_ir
                self.con["individual_rationality"] = m.addConstrs(
                    (dual_objs[cid] - bench_costs[cid] <= sigma_ir[cid] for cid in d.member_ids),
                    name="individual_rationality",
                )
                slack_penalty_expr += self.slack_penalty * gp.quicksum(sigma_ir[cid] for cid in d.member_ids)
            else:
                self.con["individual_rationality"] = m.addConstrs(
                    (dual_objs[cid] <= bench_costs[cid] for cid in d.member_ids),
                    name="individual_rationality",
                )

        m.setObjective(meter_cost + private_cost + slack_penalty_expr, GRB.MINIMIZE)
        m.update()
        if self.budget_balance or self.individual_rationality:
            self._warm_start_from_cap_only()
        elif self.dp_start is not None:
            # A known optimal solution as MIP start (see load_dp_start): DP with the cap only has many
            # optimal solutions with the same cost (prices in hours where no member can respond, and
            # schedules of indifferent members), and the start makes every run report the same one.
            # Only a hint: Gurobi still proves optimality and replaces it if it is not optimal.
            self.set_start(self.dp_start)
        return self

    def _warm_start_from_cap_only(self) -> None:
        """Give Gurobi the solution of DP with the cap only as a MIP start.

        That solution is a complete KKT point (prices, schedules, duals and binaries) that the
        cap-only model finds in seconds. With BB or IR added, the lower bound is the cost of C
        from the first second; what takes time is finding any feasible point, so without a start
        the hard BB + IR variant can hit the time limit with no solution at all. The start is a
        hint only: no constraint or objective is changed, and Gurobi discards it if it does not
        fit. For the slack variant it is always feasible (the slacks absorb the violations).
        """
        base = Community(
            data=self.data,
            contract_type="DP",
            price_discrimination=self.price_discrimination,
            use_sos1=self.use_sos1,
            time_limit=self.time_limit,
            mip_gap=1e-3,   # the start only needs to be feasible; 0.1 % as in the step-4 runs
        ).build()
        base.m.optimize()
        if base.m.SolCount == 0:
            return
        start = {v.VarName: v.X for v in base.m.getVars()}
        for v in self.m.getVars():
            if v.VarName in start:
                v.Start = start[v.VarName]

    def set_start(self, values: dict[str, float]) -> None:
        """Use a known solution (variable name -> value) as MIP start; replaces the cap-only start."""
        for v in self.m.getVars():
            if v.VarName in values:
                v.Start = values[v.VarName]

    def _solve_stochastic_dp(self) -> StochasticResults:
        """Optimize and extract the common SDP price plus scenario recourse."""
        if self.m is None or not self.var:
            raise RuntimeError("Community SDP model must be built before solving")
        if self.fixed_response_objective is not None:
            social_cost = self.m.getObjective()
            self.m.setObjective(self.fixed_response_objective)
            self.m.optimize()
            if self.m.Status != GRB.OPTIMAL:
                raise RuntimeError("Fixed-price SDP did not certify the minimum household cost")
            # At a fixed tariff the household objectives are independent. Their
            # summed minimum pins every household to its own optimal-response set.
            self.m.addConstr(self.fixed_response_objective == self.m.ObjVal,
                             name="optimal_household_responses")
            self.m.setObjective(social_cost)
            self.fixed_response_objective = None
        self.m.optimize()
        return self._extract_stochastic_dp()

    def _extract_stochastic_dp(self) -> StochasticResults:
        """Validate and extract the current SDP incumbent without solving again."""
        status = _status_name(self.m.Status)
        if self.m.Status == GRB.TIME_LIMIT and self.m.SolCount == 0:
            raise RuntimeError(
                f"SDP TIME_LIMIT after {self.m.Runtime:.3f} s: no feasible incumbent found. "
                "No tariff was extracted; feasibility remains undetermined."
            )
        if self.m.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT):
            raise RuntimeError(f"Community formulation SDP ended with status {status}")

        # Extract the shared policy once, then retain hourly recourse by scenario.
        T = list(range(self.data.members[0].n_hours))
        hourly = pd.DataFrame(index=pd.Index(T, name="hour"))
        hourly["internal_price"] = [self.var["internal_price"][t].X for t in T]
        if self.price_discrimination:
            for cid in self.data.member_ids:
                hourly[f"{cid}_internal_price"] = [self.var["member_internal_price"][cid][t].X for t in T]

        expected_true_cost = 0.0
        expected_model_meter_cost = 0.0
        expected_net_meter_bill = 0.0
        expected_settlement_balance = 0.0
        scenario_results = {}
        for sid, probability in self.scenario_probabilities.items():
            ds = self.scenario_data[sid]
            recourse = self.var["scenarios"][sid]
            imp = recourse["import"]
            exp = recourse["export"]
            excess = recourse["excess"]
            members = recourse["members"]

            prefix = f"s{sid}_"
            hourly[f"{prefix}community_import"] = [imp[t].X for t in T]
            hourly[f"{prefix}community_export"] = [exp[t].X for t in T]
            hourly[f"{prefix}community_excess"] = [excess[t].X for t in T]

            scenario_private_cost = 0.0
            net_flow = np.zeros(len(T), dtype=float)
            for member in ds.members:
                cid = member.consumer_id
                v = members[cid]
                for name, variables in v.items():
                    hourly[f"{prefix}{cid}_{name}"] = [variables[t].X for t in T]
                member_net_flow = np.array([
                    v["load"][t].X - v["pv"][t].X
                    + (v["charge"][t].X - v["discharge"][t].X if member.has_battery else 0.0)
                    for t in T
                ])
                net_flow += member_net_flow
                pv_cost = float(member.pv_marginal_cost) * sum(v["pv"][t].X for t in T)
                dev_cost = float(member.linear_disutility) * sum((v["delta_pos"][t].X + v["delta_neg"][t].X) for t in T)
                scenario_private_cost += pv_cost + dev_cost

            contract = ds.contract
            first = ds.members[0]
            beta = contract.tariff_discount_ratio
            alpha = contract.penalty_DKK_per_kWh
            discounted_import = (1 - beta) * first.import_tariff
            discounted_export = (1 - beta) * first.export_tariff
            scenario_model_meter_cost = sum(
                float(first.energy_price[t]) * (imp[t].X - exp[t].X)
                + discounted_import * imp[t].X
                + discounted_export * exp[t].X
                + (alpha - discounted_import) * excess[t].X
                for t in T
            )
            net_import = np.maximum(net_flow, 0.0)
            net_export = np.maximum(-net_flow, 0.0)
            net_excess = np.maximum(net_import - np.asarray(contract.capacity_limit_kW, dtype=float), 0.0)
            scenario_meter_cost = float(sum(
                float(first.energy_price[t]) * (net_import[t] - net_export[t])
                + discounted_import * net_import[t]
                + discounted_export * net_export[t]
                + (alpha - discounted_import) * net_excess[t]
                for t in T
            ))
            modeled_import = np.array([imp[t].X for t in T])
            modeled_export = np.array([exp[t].X for t in T])
            modeled_excess = np.array([excess[t].X for t in T])
            if not (
                np.allclose(modeled_import, net_import, rtol=1e-7, atol=1e-6)
                and np.allclose(modeled_export, net_export, rtol=1e-7, atol=1e-6)
                and np.allclose(modeled_excess, net_excess, rtol=1e-7, atol=1e-6)
                and np.isclose(scenario_model_meter_cost, scenario_meter_cost, rtol=1e-7, atol=1e-5)
            ):
                raise RuntimeError(
                    f"SDP meter accounting did not reconcile with net flow in scenario {sid!r}"
                )
            hourly[f"{prefix}community_net_flow"] = net_flow
            hourly[f"{prefix}community_import_from_net"] = net_import
            hourly[f"{prefix}community_export_from_net"] = net_export
            hourly[f"{prefix}community_excess_from_net"] = net_excess

            true_cost = scenario_meter_cost + scenario_private_cost
            expected_true_cost += probability * true_cost
            expected_model_meter_cost += probability * scenario_model_meter_cost
            expected_net_meter_bill += probability * scenario_meter_cost

            scenario_settlement = {}
            for member in ds.members:
                cid = member.consumer_id
                v = members[cid]
                net_q = [v["load"][t].X - v["pv"][t].X + (v["charge"][t].X - v["discharge"][t].X if member.has_battery else 0.0) for t in T]
                price = [self.var["internal_price"][t].X for t in T]
                if self.price_discrimination:
                    price = [self.var["member_internal_price"][cid][t].X for t in T]
                payment = float(sum(p * q for p, q in zip(price, net_q)))
                private = float(member.pv_marginal_cost * sum(v["pv"][t].X for t in T) + member.linear_disutility * sum(v["delta_pos"][t].X + v["delta_neg"][t].X for t in T))
                scenario_settlement[cid] = {"payment_DKK": payment, "private_cost_DKK": private, "total_cost_DKK": payment + private}
            settlement_balance = sum(
                entry["payment_DKK"] for entry in scenario_settlement.values()
            ) - scenario_meter_cost
            expected_settlement_balance += probability * settlement_balance
            scenario_results[sid] = {
                "probability": probability,
                "meter_cost_DKK": float(scenario_meter_cost),
                "model_meter_cost_DKK": float(scenario_model_meter_cost),
                "meter_reconciliation_error_DKK": float(scenario_model_meter_cost - scenario_meter_cost),
                "settlement_balance_DKK": float(settlement_balance),
                "private_cost_DKK": float(scenario_private_cost),
                "true_social_cost_DKK": float(true_cost),
                "settlement": scenario_settlement,
                "index": ds.hyperparameters.get("scenario", {}).get("index"),
                "theta": ds.hyperparameters.get("scenario", {}).get("theta"),
            }

        expected_bb = self.risk_formulation != "chance" or self.chance_excess_margin is not None
        if self.budget_balance and expected_bb and not np.isclose(
            expected_settlement_balance, 0.0, rtol=1e-7, atol=1e-5
        ):
            raise RuntimeError(
                "SDP expected budget balance did not reconcile with settlement payments "
                "and net-flow meter bills"
            )

        risk_meta = {
            "formulation": self.risk_formulation,
            "risk_alpha": self.risk_alpha,
            "risk_aversion": self.risk_aversion,
            "chance_probability": self.chance_probability,
            "chance_excess_margin": self.chance_excess_margin,
            "chance_protected_constraints": (
                [name for enabled, name in (
                    (self.budget_balance, "budget_balance"),
                    (self.individual_rationality, "individual_rationality"),
                ) if enabled]
                if self.risk_formulation == "chance" and self.chance_excess_margin is None
                else ["hourly_import_excess"] if self.risk_formulation == "chance" else []
            ),
            "fixed_price_evaluation": self.fixed_prices is not None,
            "stochastic_constraints": dict(self.stochastic_constraints),
        }
        economics = {
            "expected_true_social_cost_DKK": float(expected_true_cost),
            "expected_model_meter_cost_DKK": float(expected_model_meter_cost),
            "expected_net_flow_meter_bill_DKK": float(expected_net_meter_bill),
            "expected_meter_reconciliation_error_DKK": float(expected_model_meter_cost - expected_net_meter_bill),
            "expected_settlement_balance_DKK": float(expected_settlement_balance),
            "risk_adjusted_objective_DKK": float(self.m.ObjVal),
        }
        if self.risk_formulation == "cvar" and "cvar_threshold" in self.var:
            cvar = self.var["cvar_threshold"].X + sum(
                self.scenario_probabilities[sid] * self.var["cvar_excess"][sid].X
                for sid in self.scenario_probabilities
            ) / (1.0 - self.risk_alpha)
            economics["cost_cvar_DKK"] = float(cvar)

        return StochasticResults(
            question="SDP",
            status=status,
            objective=float(self.m.ObjVal),
            hourly=hourly,
            scenario_results=scenario_results,
            scenario_probabilities=dict(self.scenario_probabilities),
            meta={
                "economics": economics, "risk": risk_meta,
                "solver": {
                    "solution_count": self.m.SolCount,
                    "objective_bound_DKK": self.m.ObjBound if self.m.IsMIP else (
                        self.m.ObjVal if self.m.Status == GRB.OPTIMAL else None
                    ),
                    "relative_mip_gap": self.m.MIPGap if self.m.IsMIP else (
                        0.0 if self.m.Status == GRB.OPTIMAL else None
                    ),
                    "runtime_seconds": self.m.Runtime,
                },
            },
        )

    def _meter_burn(self) -> float:
        """kWh by which the solved meter differs from the bill of the net flow.

        Counts imports and exports in the same hour, and excess above max(import - cap, 0).
        Both only add to the DSO bill, so they are never chosen in C or in DP without budget
        balance; with budget balance as an equality they could be used to "burn" a surplus.
        """
        cap = np.asarray(self.data.contract.capacity_limit_kW, dtype=float)
        T = range(self.data.members[0].n_hours)
        imp = np.array([self.var["import"][t].X for t in T])
        exp = np.array([self.var["export"][t].X for t in T])
        exc = np.array([self.var["excess"][t].X for t in T])
        return float(np.minimum(imp, exp).sum() + np.abs(exc - np.maximum(imp - cap, 0.0)).sum())

    def _add_exact_meter(self) -> None:
        """Make the meter exact with the same indicator constraints as SDP.

        One binary per hour fixes the direction of the flow and one whether the cap is exceeded,
        so the DSO bill is the one the net flow gives. Added only when needed (see solve): they
        make DP an order of magnitude slower, and the model without them is a relaxation, so a
        solution that burns nothing is already optimal for the exact meter.
        """
        m, T, cap = self.m, range(self.data.members[0].n_hours), self.data.contract.capacity_limit_kW
        imp, exp, excess = self.var["import"], self.var["export"], self.var["excess"]
        import_mode = m.addVars(T, vtype=GRB.BINARY, name="import_mode")
        over_capacity = m.addVars(T, vtype=GRB.BINARY, name="over_capacity")
        self.var["import_mode"] = import_mode
        self.var["over_capacity"] = over_capacity
        for t in T:
            capacity = float(cap[t])
            m.addGenConstrIndicator(import_mode[t], True, exp[t], GRB.EQUAL, 0.0, name=f"meter_import_only_{t}")
            m.addGenConstrIndicator(import_mode[t], False, imp[t], GRB.EQUAL, 0.0, name=f"meter_export_only_{t}")
            m.addGenConstrIndicator(over_capacity[t], True, imp[t], GRB.GREATER_EQUAL, capacity, name=f"meter_over_capacity_{t}")
            m.addGenConstrIndicator(over_capacity[t], True, excess[t] - imp[t], GRB.EQUAL, -capacity, name=f"meter_exact_excess_{t}")
            m.addGenConstrIndicator(over_capacity[t], False, imp[t], GRB.LESS_EQUAL, capacity, name=f"meter_within_capacity_{t}")
            m.addGenConstrIndicator(over_capacity[t], False, excess[t], GRB.EQUAL, 0.0, name=f"meter_zero_excess_{t}")
        m.update()

    def _optimize_and_check(self) -> str:
        """Optimize, raise if there is no solution, report the gap if not proven optimal."""
        self.m.optimize()
        status = _status_name(self.m.Status)
        if self.m.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT) or self.m.SolCount == 0:
            hint = ""
            if self.contract_type == "DP" and (self.budget_balance or self.individual_rationality) \
                    and not self.allow_infeasibility_slack:
                # Without a solution, a time limit does not prove that BB/IR cannot be met.
                hint = (" No price meeting the hard requirements was found. Run the slack variant"
                        " (allow_infeasibility_slack=True, --slack) to see which members block and by how much.")
            raise RuntimeError(f"Community formulation {self.contract_type} ended with status {status}.{hint}")
        if self.m.IsMIP and self.m.Status != GRB.OPTIMAL:
            print(f"[{self.contract_type}] {status} after {self.m.Runtime:.0f} s: best solution {self.m.ObjVal:.4f}, "
                  f"lower bound {self.m.ObjBound:.4f}, gap {self.m.MIPGap:.2%} (not proven optimal).")
        return status

    def solve(self):
        """Solve the selected formulation and return member or community results."""
        if self.contract_type == "SDP":
            return self._solve_stochastic_dp()
        if self.contract_type not in ("C", "DP"):
            return {member_id: consumer.solve() for member_id, consumer in self.consumers.items()}
        if self.m is None or not self.var:
            raise RuntimeError(f"Community {self.contract_type} model must be built before solving.")

        status = self._optimize_and_check()

        # DP: if the solution burns money at the meter, make the meter exact and solve again.
        exact_meter = False
        if self.contract_type == "DP":
            burn = self._meter_burn()
            if burn > 1e-6:
                print(f"[DP] the meter differs from the net-flow bill by {burn:.4f} kWh; "
                      "adding the exact meter (as in SDP) and solving again.")
                self._add_exact_meter()
                exact_meter = True
                status = self._optimize_and_check()

        d, T = self.data, list(range(self.data.members[0].n_hours))
        contract, first = d.contract, d.members[0]

        hourly = pd.DataFrame(index=pd.Index(T, name="hour"))
        hourly["energy_price"] = first.energy_price
        hourly["community_import"] = [self.var["import"][t].X for t in T]
        hourly["community_export"] = [self.var["export"][t].X for t in T]
        hourly["community_excess"] = [self.var["excess"][t].X for t in T]
        hourly["capacity"] = contract.capacity_limit_kW

        if self.contract_type == "C":
            hourly["dual_internal_price"] = [self.con["balance"][t].Pi for t in T]
            hourly["dual_capacity"] = [-self.con["capacity"][t].Pi for t in T]
        else:
            hourly["dual_internal_price"] = [self.var["internal_price"][t].X for t in T]
            hourly["dual_capacity"] = np.zeros(len(T))
            if self.price_discrimination:
                for member in d.members:
                    cid = member.consumer_id
                    hourly[f"{cid}_internal_price"] = [
                        self.var["member_internal_price"][cid][t].X for t in T
                    ]

        for member in d.members:
            for name, variables in self.var["members"][member.consumer_id].items():
                hourly[f"{member.consumer_id}_{name}"] = [variables[t].X for t in T]

        # Alias columns expected by plotting.py
        hourly["price"] = first.energy_price
        hourly["import"] = hourly["community_import"]
        hourly["export"] = hourly["community_export"]
        hourly["load"] = sum(hourly[f"{m.consumer_id}_load"] for m in d.members)
        hourly["pv"] = sum(hourly[f"{m.consumer_id}_pv"] for m in d.members)
        hourly["pv_available"] = sum(m.pv_available for m in d.members)
        hourly["reference_load"] = sum(m.reference_load for m in d.members)
        hourly["dual_balance"] = -hourly["dual_internal_price"]

        # Calculate community economics
        energy = first.energy_price * (hourly["community_import"] - hourly["community_export"])
        tariff = (
            (1 - contract.tariff_discount_ratio) * first.import_tariff * hourly["community_import"]
            + (1 - contract.tariff_discount_ratio) * first.export_tariff * hourly["community_export"]
        )
        penalty = (
            contract.penalty_DKK_per_kWh - (1 - contract.tariff_discount_ratio) * first.import_tariff
        ) * hourly["community_excess"]
        dso_cost = float((energy + tariff + penalty).sum())

        # Each member's cost alone, without contract (R) and with its own contract (I), so every run
        # reports each member's gain against both, as in Question 1. Independent of the IR switch.
        alone = {}
        for bench in ("R", "I"):
            bench_res = Community(data=d, contract_type=bench).build().solve()
            alone[bench] = {cid: float(res.objective) for cid, res in bench_res.items()}

        # Per-member settlement and welfare summary
        settlement = {}
        total_collected = 0.0
        for member in d.members:
            cid = member.consumer_id
            net_q = (
                hourly[f"{cid}_load"]
                - hourly[f"{cid}_pv"]
                + (hourly[f"{cid}_charge"] - hourly[f"{cid}_discharge"] if member.has_battery else 0.0)
            )
            p_vec = (
                hourly[f"{cid}_internal_price"]
                if (self.contract_type == "DP" and self.price_discrimination)
                else hourly["dual_internal_price"]
            )
            payment = float((p_vec * net_q).sum())
            priv = float(
                (
                    member.pv_marginal_cost * hourly[f"{cid}_pv"]
                    + member.linear_disutility * (hourly[f"{cid}_delta_pos"] + hourly[f"{cid}_delta_neg"])
                ).sum()
            )
            settlement[cid] = {
                "payment_DKK": payment,
                "private_cost_DKK": priv,
                "total_cost_DKK": payment + priv,
            }
            for bench in ("R", "I"):
                # Positive gain: the member is better off in the community than alone.
                settlement[cid][f"cost_alone_{bench}_DKK"] = alone[bench][cid]
                settlement[cid][f"gain_vs_{bench}_DKK"] = alone[bench][cid] - (payment + priv)
            if hasattr(self, "benchmark_costs") and cid in self.benchmark_costs:
                settlement[cid]["benchmark_cost_DKK"] = self.benchmark_costs[cid]
                settlement[cid]["ir_gain_DKK"] = self.benchmark_costs[cid] - (payment + priv)
            total_collected += payment

        economics = {
            "energy_cost": float(energy.sum()),
            "tariff_cost": float(tariff.sum()),
            "excess_penalty_cost": float(penalty.sum()),
            "dso_cost": dso_cost,
            "collected_from_members": total_collected,
            "manager_budget_surplus": total_collected - dso_cost,
        }
        if "slack_BB_deficit" in self.var:
            economics["slack_BB_deficit_DKK"] = float(self.var["slack_BB_deficit"].X)
            economics["slack_BB_surplus_DKK"] = float(self.var["slack_BB_surplus"].X)
        if "slack_IR" in self.var:
            economics["total_slack_IR_DKK"] = float(
                sum(self.var["slack_IR"][cid].X for cid in d.member_ids)
            )

        true_social_cost = dso_cost + sum(s["private_cost_DKK"] for s in settlement.values())

        return Results(
            question=self.contract_type,
            status=status,
            objective=true_social_cost,
            hourly=hourly,
            duals={
                "capacity_rent": float(np.dot(hourly["dual_capacity"], contract.capacity_limit_kW))
            },
            meta={
                "economics": economics, "settlement": settlement, "exact_meter_added": exact_meter,
                # Solver figures to report for every run (Table 12: solution time and optimality gap).
                "solver": {
                    "runtime_s": round(float(self.m.Runtime), 2),
                    "mip_gap": float(self.m.MIPGap) if self.m.IsMIP else 0.0,
                    "lower_bound": float(self.m.ObjBound) if self.m.IsMIP else float(self.m.ObjVal),
                    "exact_meter_added": exact_meter,
                },
            },
        )


def load_dp_start(community: str, day: str) -> dict[str, float] | None:
    """The solution of DP with the cap only reported in Question 2, step 3 (data/q2_dp_solution_<community>_<day>.csv).

    DP with the cap only has many optimal solutions with the same cost: in hours where no member can
    respond, any price in a range gives the same dispatch, and indifferent members can split their
    consumption in several ways. This file holds every variable of the solution reported in Section 2.3
    (prices, schedules, duals, binaries). Used as MIP start, it makes every DP run (step 3, step 4, the
    base point of the sensitivity study) report that same optimal solution. None if there is no file.
    """
    path = Path(__file__).resolve().parents[1] / "data" / f"q2_dp_solution_{community}_{day}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=0)["value"].to_dict()


class CommunityOptimizationModel:
    """Build and solve a community formulation from shared community data.

    R/I use independent member meters; C, DP, and SDP use one joint community meter.
    """

    _SUPPORTED_FORMULATIONS = {"R", "I", "C", "DP", "SDP"}

    def __init__(
        self,
        community: CommunityData,
        formulation: str,
        verbose: bool = False,
        **kwargs,
    ):
        # Store the input configuration and normalize formulation names so
        # callers can use either lowercase or uppercase identifiers.
        self.community = community
        self.formulation = formulation.upper()
        self.verbose = verbose
        self.kwargs = kwargs

        # The underlying model and its results are created lazily by solve()
        # and remain unset until the corresponding workflow step completes.
        self.model: Community | None = None
        self.results: dict[str, Results] | Results | StochasticResults | None = None

        # Reject invalid community data before constructing any solver model.
        self._validate_community()

    def _validate_community(self) -> None:
        """Validate dimensions shared by every member model."""
        # A community must contain at least one member and one time period.
        if not self.community.members:
            raise ValueError("CommunityOptimizationModel requires at least one member.")

        n_hours = self.community.members[0].n_hours
        if n_hours == 0:
            raise ValueError("Community members must contain at least one time period.")

        # All members participate in the same hourly optimization horizon.
        if any(member.n_hours != n_hours for member in self.community.members):
            raise ValueError("All community members must use the same time horizon.")

        # Only the formulations implemented by Community are accepted.
        if self.formulation not in self._SUPPORTED_FORMULATIONS:
            raise NotImplementedError(
                f"Formulation {self.formulation!r} is not implemented; "
                f"available formulations: {sorted(self._SUPPORTED_FORMULATIONS)}."
            )

    def build_model(self) -> "CommunityOptimizationModel":
        """Construct fresh member models for the selected formulation."""
        # Build a new underlying Community model so repeated calls start from
        # a clean formulation rather than reusing a solved model.
        self.model = Community(
            data=self.community,
            contract_type=self.formulation,
            verbose=self.verbose,
            **self.kwargs,
        )
        self.model.build()

        # Building invalidates any results from a previous model instance.
        self.results = None
        return self

    def solve(self) -> dict[str, Results] | Results | StochasticResults:
        """Solve the selected formulation."""
        # Construct the model on first use, keeping the public workflow lazy.
        if self.model is None:
            self.build_model()

        if self.model is None:
            raise RuntimeError("CommunityOptimizationModel failed to build its member models.")

        # Delegate optimization and result extraction to the formulation-specific
        # Community implementation, then cache the returned results.
        self.results = self.model.solve()
        return self.results

    def extract_results(self) -> dict[str, Results] | Results | StochasticResults:
        """Return solved member results without re-solving the models."""
        # Results are only available after a successful solve().
        if self.results is None:
            raise RuntimeError("CommunityOptimizationModel has not been solved yet.")
        return self.results


def evaluate_sdp_policy(
    data: CommunityData,
    scenarios: list[dict],
    policy: StochasticResults,
    *,
    verbose: bool = False,
    use_sos1: bool = False,
) -> StochasticResults:
    """Evaluate fixed in-sample SDP prices against a separate scenario set."""
    # Reuse the extensive-form response model but fix every first-stage price
    # to the trained policy, preventing out-of-sample price re-optimization.
    member_prices = {
        cid: policy.hourly[f"{cid}_internal_price"].to_numpy()
        for cid in data.member_ids
        if f"{cid}_internal_price" in policy.hourly
    }
    price_discrimination = bool(member_prices)
    fixed_prices = member_prices or {
        "community": policy.hourly["internal_price"].to_numpy()
    }
    return Community(
        data=data,
        contract_type="SDP",
        verbose=verbose,
        scenarios=scenarios,
        price_discrimination=price_discrimination,
        fixed_prices=fixed_prices,
        use_sos1=use_sos1,
    ).build().solve()


_STATUS = {
    GRB.OPTIMAL: "OPTIMAL", GRB.INFEASIBLE: "INFEASIBLE", GRB.UNBOUNDED: "UNBOUNDED",
    GRB.INF_OR_UNBD: "INF_OR_UNBD", GRB.TIME_LIMIT: "TIME_LIMIT", GRB.SUBOPTIMAL: "SUBOPTIMAL",
    GRB.NUMERIC: "NUMERIC", GRB.INTERRUPTED: "INTERRUPTED",
}


def _status_name(code: int) -> str:
    return _STATUS.get(code, f"STATUS_{code}")

