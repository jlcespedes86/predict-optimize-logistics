"""Asignación multi-bodega con penalización por riesgo de retraso (PuLP)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import pulp


@dataclass
class AllocationResult:
    status: str
    shipments: pd.DataFrame       # Matriz i x j de unidades enviadas x_ij
    shortage: pd.Series           # Unidades no atendidas s_j por destino
    transport_cost: float
    risk_penalty_cost: float
    shortage_penalty_cost: float
    total_cost: float


def solve_allocation(
    cost_matrix: pd.DataFrame,
    risk_matrix: pd.DataFrame,
    supply: pd.Series,
    demand: pd.Series,
    delay_penalty: float = 10.0,
    shortage_penalty: float = 1000.0,
    solver_msg: bool = False,
) -> AllocationResult:
    """
    Resuelve el problema lineal de asignación multi-origen / multi-destino:
        min  sum_{i,j} (c_ij + lambda * p_hat_ij) * x_ij + sum_j M * s_j
        s.a. sum_i x_ij + s_j == D_j   para todo destino j
             sum_j x_ij       <= C_i   para todo origen i
             x_ij >= 0, s_j >= 0
    """
    origins = list(supply.index)
    destinations = list(demand.index)

    cost = cost_matrix.reindex(index=origins, columns=destinations).fillna(0.0)
    risk = risk_matrix.reindex(index=origins, columns=destinations).fillna(0.0).clip(0.0, 1.0)

    prob = pulp.LpProblem("MultiWarehouse_RiskAllocation", pulp.LpMinimize)

    x = {
        (i, j): pulp.LpVariable(f"x_{i}_{j}", lowBound=0, cat="Continuous")
        for i in origins
        for j in destinations
    }
    s = {
        j: pulp.LpVariable(f"s_{j}", lowBound=0, cat="Continuous")
        for j in destinations
    }

    # Función objetivo
    prob += (
        pulp.lpSum(
            (float(cost.loc[i, j]) + delay_penalty * float(risk.loc[i, j])) * x[(i, j)]
            for i in origins
            for j in destinations
        )
        + pulp.lpSum(shortage_penalty * s[j] for j in destinations)
    )

    # Restricción de demanda (con holgura s_j para evitar infactibilidad)
    for j in destinations:
        prob += (
            pulp.lpSum(x[(i, j)] for i in origins) + s[j] == float(demand.loc[j]),
            f"demand_{j}",
        )

    # Restricción de capacidad en cada origen/bodega
    for i in origins:
        prob += (
            pulp.lpSum(x[(i, j)] for j in destinations) <= float(supply.loc[i]),
            f"supply_{i}",
        )

    solver = pulp.PULP_CBC_CMD(msg=solver_msg)
    prob.solve(solver)
    status = pulp.LpStatus[prob.status]

    ship_df = pd.DataFrame(
        [[pulp.value(x[(i, j)]) or 0.0 for j in destinations] for i in origins],
        index=origins,
        columns=destinations,
    )
    short_s = pd.Series({j: pulp.value(s[j]) or 0.0 for j in destinations}, name="shortage")

    t_cost = float((ship_df.values * cost.values).sum())
    r_cost = float((ship_df.values * (delay_penalty * risk.values)).sum())
    s_cost = float((short_s.values * shortage_penalty).sum())

    return AllocationResult(
        status=status,
        shipments=ship_df,
        shortage=short_s,
        transport_cost=t_cost,
        risk_penalty_cost=r_cost,
        shortage_penalty_cost=s_cost,
        total_cost=t_cost + r_cost + s_cost,
    )
