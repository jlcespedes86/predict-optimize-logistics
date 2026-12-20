import pandas as pd
import pytest

from src.optimizer import solve_allocation


def test_allocation_avoids_high_risk_route():
    """Con igual costo de transporte, debe preferir la bodega con menor riesgo de retraso."""
    cost = pd.DataFrame([[5.0], [5.0]], index=["WH_A", "WH_B"], columns=["MKT_1"])
    risk = pd.DataFrame([[0.8], [0.1]], index=["WH_A", "WH_B"], columns=["MKT_1"])
    supply = pd.Series({"WH_A": 100.0, "WH_B": 100.0})
    demand = pd.Series({"MKT_1": 60.0})

    res = solve_allocation(cost, risk, supply, demand, delay_penalty=20.0, shortage_penalty=500.0)

    assert res.status == "Optimal"
    assert res.shipments.loc["WH_B", "MKT_1"] == pytest.approx(60.0)
    assert res.shipments.loc["WH_A", "MKT_1"] == pytest.approx(0.0)
    assert res.shortage.loc["MKT_1"] == pytest.approx(0.0)


def test_allocation_handles_shortage_gracefully():
    """Si la demanda supera la oferta total, usa la holgura s_j sin volverse infactible."""
    cost = pd.DataFrame([[2.0]], index=["WH_A"], columns=["MKT_1"])
    risk = pd.DataFrame([[0.2]], index=["WH_A"], columns=["MKT_1"])
    supply = pd.Series({"WH_A": 40.0})
    demand = pd.Series({"MKT_1": 75.0})

    res = solve_allocation(cost, risk, supply, demand, delay_penalty=10.0, shortage_penalty=500.0)

    assert res.status == "Optimal"
    assert res.shipments.loc["WH_A", "MKT_1"] == pytest.approx(40.0)
    assert res.shortage.loc["MKT_1"] == pytest.approx(35.0)
    assert res.shortage_penalty_cost == pytest.approx(35.0 * 500.0)
