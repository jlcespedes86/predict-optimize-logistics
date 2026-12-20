"""Pruebas de sensibilidad y disrupción para el pipeline Predict -> Optimize."""
from __future__ import annotations

import pandas as pd

from src.optimizer import solve_allocation


def sensitivity_by_lambda(
    cost_matrix: pd.DataFrame,
    risk_matrix: pd.DataFrame,
    supply: pd.Series,
    demand: pd.Series,
    lambdas: list[float] | None = None,
    shortage_penalty: float = 1000.0,
) -> pd.DataFrame:
    """Compara el costo total comparable vs baseline ciego al riesgo para distintos lambda."""
    if lambdas is None:
        lambdas = [0.0, 5.0, 15.0, 30.0, 60.0]

    rows: list[dict[str, float]] = []
    for lam in lambdas:
        base = solve_allocation(
            cost_matrix=cost_matrix,
            risk_matrix=risk_matrix,
            supply=supply,
            demand=demand,
            delay_penalty=0.0,
            shortage_penalty=shortage_penalty,
        )
        opt = solve_allocation(
            cost_matrix=cost_matrix,
            risk_matrix=risk_matrix,
            supply=supply,
            demand=demand,
            delay_penalty=lam,
            shortage_penalty=shortage_penalty,
        )

        base_risk_cost = float((base.shipments.values * (lam * risk_matrix.values)).sum())
        base_total = base.transport_cost + base_risk_cost + base.shortage_penalty_cost

        savings = base_total - opt.total_cost
        savings_pct = (savings / base_total * 100.0) if base_total > 0 else 0.0

        rows.append({
            "lambda": lam,
            "base_total": base_total,
            "opt_total": opt.total_cost,
            "savings_abs": savings,
            "savings_pct": savings_pct,
            "opt_shortage_units": float(opt.shortage.sum()),
        })

    return pd.DataFrame(rows)


def simulate_origin_disruption(
    cost_matrix: pd.DataFrame,
    risk_matrix: pd.DataFrame,
    supply: pd.Series,
    demand: pd.Series,
    disrupted_origin: str,
    capacity_multiplier: float = 0.0,
    delay_penalty: float = 15.0,
    shortage_penalty: float = 1000.0,
) -> dict[str, float | str]:
    """Simula cierre parcial o total de un origen y mide el impacto en holgura y costo."""
    stressed_supply = supply.copy()
    if disrupted_origin in stressed_supply.index:
        stressed_supply.loc[disrupted_origin] = float(stressed_supply.loc[disrupted_origin]) * capacity_multiplier

    res = solve_allocation(
        cost_matrix=cost_matrix,
        risk_matrix=risk_matrix,
        supply=stressed_supply,
        demand=demand,
        delay_penalty=delay_penalty,
        shortage_penalty=shortage_penalty,
    )
    return {
        "disrupted_origin": disrupted_origin,
        "capacity_multiplier": capacity_multiplier,
        "status": res.status,
        "total_shortage_units": float(res.shortage.sum()),
        "transport_cost": res.transport_cost,
        "risk_penalty_cost": res.risk_penalty_cost,
        "shortage_penalty_cost": res.shortage_penalty_cost,
        "total_cost": res.total_cost,
    }
