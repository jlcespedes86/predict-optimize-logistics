import pandas as pd
import pytest

from src.stress_test import sensitivity_by_lambda, simulate_origin_disruption


def _sample_network() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    origins = ["WH_A", "WH_B"]
    destinations = ["MKT_1", "MKT_2"]

    cost = pd.DataFrame(
        [[5.0, 8.0], [5.0, 7.0]],
        index=origins,
        columns=destinations,
    )
    risk = pd.DataFrame(
        [[0.8, 0.2], [0.1, 0.6]],
        index=origins,
        columns=destinations,
    )
    supply = pd.Series({"WH_A": 120.0, "WH_B": 120.0})
    demand = pd.Series({"MKT_1": 80.0, "MKT_2": 80.0})
    return cost, risk, supply, demand


def test_sensitivity_by_lambda_monotonic_savings():
    """Con oferta holgada, el ahorro frente al baseline no decrece al subir lambda."""
    cost, risk, supply, demand = _sample_network()
    lambdas = [0.0, 10.0, 30.0]

    df_sens = sensitivity_by_lambda(
        cost_matrix=cost,
        risk_matrix=risk,
        supply=supply,
        demand=demand,
        lambdas=lambdas,
        shortage_penalty=500.0,
    )

    assert list(df_sens["lambda"]) == lambdas
    assert (df_sens["opt_shortage_units"] == 0.0).all()
    assert df_sens.loc[0, "savings_abs"] == pytest.approx(0.0)
    assert df_sens.loc[1, "savings_abs"] >= df_sens.loc[0, "savings_abs"]
    assert df_sens.loc[2, "savings_abs"] >= df_sens.loc[1, "savings_abs"]
    assert (df_sens["opt_total"] <= df_sens["base_total"] + 1e-6).all()


def test_simulate_origin_disruption_creates_expected_shortage():
    """Anular la capacidad de un origen debe dejar quiebre exacto cuando falta oferta."""
    cost, risk, supply, demand = _sample_network()

    res = simulate_origin_disruption(
        cost_matrix=cost,
        risk_matrix=risk,
        supply=supply,
        demand=demand,
        disrupted_origin="WH_A",
        capacity_multiplier=0.0,
        delay_penalty=15.0,
        shortage_penalty=500.0,
    )

    # Demanda total = 160; tras anular WH_A queda solo WH_B con 120 -> quiebre 40.
    assert res["status"] == "Optimal"
    assert res["total_shortage_units"] == pytest.approx(40.0)
    assert res["shortage_penalty_cost"] == pytest.approx(40.0 * 500.0)
