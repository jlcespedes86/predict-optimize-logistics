"""Entrenamiento y calibración de probabilidad de retraso (p_hat) para logística."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Preprocesador compatible con modelos tabulares y calibración."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )


def fit_calibrated_risk_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "late_delivery_risk",
    group_col: str | None = None,
    random_state: int = 42,
) -> tuple[CalibratedClassifierCV, dict[str, float]]:
    """
    Entrena un clasificador HistGradientBoosting calibrado con sigmoid/isotonic
    usando validación cruzada agrupada cuando existe group_col (evita fuga por ruta/cliente).
    """
    X = df[feature_cols].copy()
    y = df[target_col].astype(int).to_numpy()

    cat_cols = [c for c in feature_cols if X[c].dtype == "object" or str(X[c].dtype).startswith("category")]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    preprocessor = build_preprocessor(num_cols, cat_cols)
    base_model = Pipeline([
        ("prep", preprocessor),
        ("clf", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=random_state)),
    ])

    cv = GroupKFold(n_splits=5) if (group_col and group_col in df.columns and df[group_col].nunique() >= 5) else 5
    groups = df[group_col] if isinstance(cv, GroupKFold) else None

    oof_proba = np.zeros(len(df), dtype=float)
    splitter = cv.split(X, y, groups=groups) if isinstance(cv, GroupKFold) else None

    if splitter is not None:
        for tr_idx, va_idx in splitter:
            m = Pipeline([
                ("prep", build_preprocessor(num_cols, cat_cols)),
                ("clf", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=random_state)),
            ])
            m.fit(X.iloc[tr_idx], y[tr_idx])
            oof_proba[va_idx] = m.predict_proba(X.iloc[va_idx])[:, 1]
    else:
        from sklearn.model_selection import cross_val_predict
        oof_proba = cross_val_predict(base_model, X, y, cv=cv, method="predict_proba")[:, 1]

    metrics = {
        "oof_roc_auc": float(roc_auc_score(y, oof_proba)) if len(np.unique(y)) > 1 else float("nan"),
        "oof_brier": float(brier_score_loss(y, oof_proba)),
    }

    calibrated = CalibratedClassifierCV(estimator=base_model, method="sigmoid", cv=3)
    calibrated.fit(X, y)
    return calibrated, metrics


def build_risk_matrix(
    df: pd.DataFrame,
    model: CalibratedClassifierCV,
    feature_cols: list[str],
    origin_col: str,
    dest_col: str,
    origins: list[str],
    destinations: list[str],
    fallback_risk: float = 0.25,
) -> pd.DataFrame:
    """Genera la matriz p_hat (origen x destino) agregando probabilidades calibradas."""
    cols_needed = list(dict.fromkeys([origin_col, dest_col] + list(feature_cols)))
    scored = df[cols_needed].copy()
    X_score = scored[list(feature_cols)]
    scored["p_hat"] = np.clip(model.predict_proba(X_score)[:, 1], 0.0, 1.0)

    piv = scored.pivot_table(index=origin_col, columns=dest_col, values="p_hat", aggfunc="mean")
    return piv.reindex(index=origins, columns=destinations).fillna(fallback_risk)
