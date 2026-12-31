"""Reusable data validation, EDA, and modeling functions for occupancy detection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.model_selection import GridSearchCV

FEATURES = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
TARGET = "Occupancy"
REQUIRED_COLUMNS = (*FEATURES, TARGET)
RANDOM_STATE = 42


def validate_sensor_records(records: Sequence[Mapping[str, Any]]) -> None:
    """Validate raw sensor dictionaries for schema completeness, finite values, and binary labels."""
    if not records:
        raise ValueError("El dataset de ocupación está vacío.")

    seen_classes: set[int] = set()
    for idx, row in enumerate(records):
        missing = [col for col in REQUIRED_COLUMNS if col not in row]
        if missing:
            raise ValueError(f"Faltan columnas requeridas en fila {idx}: {missing}")
        for col in FEATURES:
            raw_val = row[col]
            if raw_val is None:
                raise ValueError(f"Valor nulo en '{col}' (fila {idx})")
            val = float(raw_val)
            if not math.isfinite(val):
                raise ValueError(f"Valor no finito en '{col}' (fila {idx}): {raw_val!r}")
            if col in {"Humidity", "Light", "CO2", "HumidityRatio"} and val < 0.0:
                raise ValueError(f"Valor físico negativo inválido en '{col}' (fila {idx}): {val}")

        target_raw = row[TARGET]
        if target_raw is None or float(target_raw) not in {0.0, 1.0}:
            raise ValueError(f"Etiqueta '{TARGET}' inválida en fila {idx}: {target_raw!r}")
        seen_classes.add(int(float(target_raw)))

    if seen_classes != {0, 1}:
        raise ValueError("El dataset requiere ambas clases de ocupación (0 y 1).")


def validate_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Validate a pandas DataFrame before EDA or model training."""
    missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")
    if data.empty:
        raise ValueError("El DataFrame está vacío.")
    clean = data[list(REQUIRED_COLUMNS)].copy()
    if clean.isna().any().any():
        raise ValueError("El DataFrame contiene valores NaN; limpie o impute antes de entrenar.")
    unique_targets = set(clean[TARGET].unique().tolist())
    if not unique_targets.issubset({0, 1}) or len(unique_targets) < 2:
        raise ValueError(f"La columna '{TARGET}' debe ser binaria con clases {{0, 1}}.")
    return clean


def resolve_safe_output_dir(output_dir: str | Path) -> Path:
    """Reject null-byte paths and ensure directory creation is safe."""
    raw = str(output_dir)
    if "\x00" in raw or not raw.strip():
        raise ValueError("Ruta de salida inválida.")
    out = Path(raw).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_dataset(dataset_id: int = 357) -> pd.DataFrame:
    """Download the UCI Occupancy Detection data and return numeric sensor readings."""
    import pandas as pd
    from ucimlrepo import fetch_ucirepo

    if dataset_id <= 0:
        raise ValueError("dataset_id debe ser un entero positivo.")
    occupancy = fetch_ucirepo(id=dataset_id)
    data = occupancy.data.features[FEATURES].copy()
    data[TARGET] = occupancy.data.targets[TARGET]
    return data.apply(pd.to_numeric, errors="coerce")


def plot_eda(
    data: pd.DataFrame,
    output_dir: str | Path | None = None,
    *,
    close_figure: bool = False,
) -> tuple[plt.Figure, pd.Series]:
    """Plot CO2 by occupancy and sensor correlations; optionally save and/or close the figure."""
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    clean = validate_dataset(data)
    correlation_matrix = clean.corr(numeric_only=True)
    sensor_correlations = (
        correlation_matrix[TARGET]
        .drop(TARGET)
        .sort_values(key=np.abs, ascending=False)
    )

    figure, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.boxplot(
        ax=axes[0],
        data=clean,
        x=TARGET,
        y="CO2",
        color="steelblue",
    )
    axes[0].set_title("CO2 levels by room occupancy")
    axes[0].set_xlabel("Occupancy (0 = empty, 1 = occupied)")
    axes[0].set_ylabel("CO2 (ppm)")

    sns.heatmap(
        correlation_matrix,
        ax=axes[1],
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
    )
    axes[1].set_title("Correlation between sensor readings and occupancy")
    figure.tight_layout()

    if output_dir is not None:
        output_path = resolve_safe_output_dir(output_dir)
        figure.savefig(output_path / "occupancy-eda.png", dpi=160, bbox_inches="tight")

    if close_figure:
        plt.close(figure)

    return figure, sensor_correlations


def evaluate_baselines(data: pd.DataFrame, cv: int = 5) -> pd.DataFrame:
    """Compare three classifiers with stratified cross-validation (Accuracy, F1, ROC AUC)."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    if cv < 2:
        raise ValueError("cv debe ser al menos 2.")
    clean = validate_dataset(data)
    features, _, target, _ = train_test_split(
        clean[FEATURES],
        clean[TARGET].astype(int),
        test_size=0.2,
        stratify=clean[TARGET],
        random_state=RANDOM_STATE,
    )
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    }

    results = []
    for name, model in models.items():
        scores = cross_validate(
            model,
            features,
            target,
            cv=splitter,
            scoring=("accuracy", "f1", "roc_auc"),
            n_jobs=-1,
        )
        results.append(
            {
                "Model": name,
                "Mean accuracy": float(scores["test_accuracy"].mean()),
                "Standard deviation": float(scores["test_accuracy"].std()),
                "Mean F1": float(scores["test_f1"].mean()),
                "Mean ROC AUC": float(scores["test_roc_auc"].mean()),
            }
        )

    return pd.DataFrame(results).sort_values("Mean accuracy", ascending=False)


def tune_knn(
    data: pd.DataFrame,
    cv: int = 5,
) -> tuple[GridSearchCV, float]:
    """Tune KNN on a stratified training split and return (GridSearchCV, test_accuracy)."""
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if cv < 2:
        raise ValueError("cv debe ser al menos 2.")
    clean = validate_dataset(data)
    x_train, x_test, y_train, y_test = train_test_split(
        clean[FEATURES],
        clean[TARGET].astype(int),
        test_size=0.2,
        stratify=clean[TARGET],
        random_state=RANDOM_STATE,
    )

    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    pipeline = make_pipeline(StandardScaler(), KNeighborsClassifier())
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={"kneighborsclassifier__n_neighbors": [3, 5, 7, 9, 11, 15, 21]},
        cv=splitter,
        scoring="accuracy",
        n_jobs=-1,
    )
    search.fit(x_train, y_train)
    return search, float(search.score(x_test, y_test))
