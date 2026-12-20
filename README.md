# Predict -> Optimize Logistics (`predict-optimize-logistics`)

Pipeline modular en Python que conecta **Machine Learning calibrado** (`HistGradientBoostingClassifier` + `CalibratedClassifierCV` con validación `GroupKFold` por `Order Id`) con **optimización lineal en `PuLP`** para asignar capacidad multi-origen (`Order Region`) hacia mercados (`Market`) bajo riesgo de retraso.

## Metodología
1. **Predicción ex-ante ($\hat{p}_{ij}$):** Estima `Late_delivery_risk` evitando fuga de datos (sin variables post-entrega como días reales o estado de envío).
2. **Optimización MILP/LP (`src/optimizer.py`):** Minimiza costo de transporte + penalización por riesgo ($\lambda \cdot \hat{p}_{ij}$) + holgura de quiebre ($M \cdot s_j$), respetando capacidad de origen y balance de demanda.
3. **Estrés y sensibilidad (`src/stress_test.py`):** Evalúa el valor de $\hat{p}_{ij}$ al variar $\lambda$ y simula cierres de origen.

## Resultados de referencia (DataCo, muestra 25,000 filas)
- **Métricas OOF:** ROC AUC `0.7212` | Brier Score `0.1990` | Tasa base de retraso `0.551`
- **Sensibilidad a $\lambda$ (vs. baseline ciego al riesgo):**
  - $\lambda = 0$: `$0.00` (`0.00%`)
  - $\lambda = 15$: `$2,923.35` (`0.35%`)
  - $\lambda = 60$: `$20,053.43` (`0.93%`)
- **Cierre total de `Central America`:** `1,672.8` unidades de quiebre | Costo total `$2,472,055.76` (transporte `$376,456.01`, riesgo `$422,799.75`, quiebre `$1,672,800.00`)

## Supuestos y límites
- `data/raw/DataCoSupplyChainDataset.csv` está excluido del repositorio (`.gitignore`).
- Costos unitarios, holgura de oferta (`1.15x`) y penalizaciones ($\lambda$, $M$) son proxies operativos documentados para fines analíticos.

## Ejecución
```bash
pytest tests -q
python -m src.run_pipeline
