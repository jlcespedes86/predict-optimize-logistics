"""Pipeline end-to-end Predict -> Optimize sobre DataCo Supply Chain."""
from __future__ import annotations

import pandas as pd
import numpy as np

from src.risk_model import fit_calibrated_risk_model, build_risk_matrix
from src.optimizer import solve_allocation


DATA_PATH = "data/raw/DataCoSupplyChainDataset.csv"
TARGET_COL = "Late_delivery_risk"
ORIGIN_COL = "Order Region"
DEST_COL = "Market"
GROUP_COL = "Order Id"

FEATURE_COLS = [
    "Shipping Mode",
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount Rate",
    "Category Name",
    "Market",
    "Order Region",
]


def main() -> None:
    df = pd.read_csv(DATA_PATH, encoding="latin1", low_memory=False)

    # Muestreo opcional para iteración rápida (pon None para correr las 180.519 filas)
    sample_n = 25000
    if sample_n and len(df) > sample_n:
        df = df.sample(n=sample_n, random_state=42).reset_index(drop=True)

    print(f"Dataset cargado: {df.shape[0]:,} filas | Tasa de retraso real: {df[TARGET_COL].mean():.3f}")

    # 1. Etapa ML: Predicción calibrada de riesgo p_hat
    model, metrics = fit_calibrated_risk_model(
        df=df,
        feature_cols=FEATURE_COLS,
        target_col=TARGET_COL,
        group_col=GROUP_COL,
        random_state=42,
    )
    print(f"Métricas OOF -> ROC AUC: {metrics['oof_roc_auc']:.4f} | Brier Score: {metrics['oof_brier']:.4f}")

    origins = sorted(df[ORIGIN_COL].dropna().unique().tolist())
    destinations = sorted(df[DEST_COL].dropna().unique().tolist())

    risk_matrix = build_risk_matrix(
        df=df,
        model=model,
        feature_cols=FEATURE_COLS,
        origin_col=ORIGIN_COL,
        dest_col=DEST_COL,
        origins=origins,
        destinations=destinations,
        fallback_risk=float(df[TARGET_COL].mean()),
    )

    # 2. Parámetros operativos derivados de los datos
    demand = df.groupby(DEST_COL)["Order Item Quantity"].sum().reindex(destinations).fillna(0.0)
    # Capacidad con 15% de holgura respecto al volumen histórico despachado por cada región
    supply = (
        df.groupby(ORIGIN_COL)["Order Item Quantity"].sum().reindex(origins).fillna(0.0) * 1.15
    )
    # Costo unitario proxy basado en días programados y precio medio de ruta
    avg_days = df.pivot_table(
        index=ORIGIN_COL, columns=DEST_COL, values="Days for shipment (scheduled)", aggfunc="mean"
    ).reindex(index=origins, columns=destinations)
    cost_matrix = (avg_days.fillna(avg_days.stack().mean()) * 2.5)

    # 3. Etapa Optimización: Baseline (solo transporte) vs Predict->Optimize (transporte + riesgo)
    delay_penalty = 15.0
    baseline = solve_allocation(
        cost_matrix=cost_matrix,
        risk_matrix=risk_matrix,
        supply=supply,
        demand=demand,
        delay_penalty=0.0,
        shortage_penalty=1000.0,
    )
    optimized = solve_allocation(
        cost_matrix=cost_matrix,
        risk_matrix=risk_matrix,
        supply=supply,
        demand=demand,
        delay_penalty=delay_penalty,
        shortage_penalty=1000.0,
    )

    # Costo total real comparable usando la misma penalización por riesgo (lambda = 15.0)
    base_real_risk = float((baseline.shipments.values * (delay_penalty * risk_matrix.values)).sum())
    base_comparable = baseline.transport_cost + base_real_risk + baseline.shortage_penalty_cost

    print("\n=== Comparativa Operativa (lambda = 15.0) ===")
    print(f"Baseline (ciego al riesgo) -> Status: {baseline.status} | Transporte: ${baseline.transport_cost:,.0f} | Riesgo real: ${base_real_risk:,.0f} | Total: ${base_comparable:,.0f}")
    print(f"Predict -> Optimize        -> Status: {optimized.status} | Transporte: ${optimized.transport_cost:,.0f} | Riesgo real: ${optimized.risk_penalty_cost:,.0f} | Total: ${optimized.total_cost:,.0f}")
    saving = base_comparable - optimized.total_cost
    pct = (saving / base_comparable * 100.0) if base_comparable > 0 else 0.0
    print(f"Ahorro esperado total: ${saving:,.0f} ({pct:.2f}%)")

    # Guardar salidas limpias en reports/
    risk_matrix.round(4).to_csv("reports/risk_matrix_region_market.csv")
    optimized.shipments.round(2).to_csv("reports/optimal_shipments.csv")
    print("\nArtefactos guardados en reports/: risk_matrix_region_market.csv, optimal_shipments.csv")


if __name__ == "__main__":
    main()
