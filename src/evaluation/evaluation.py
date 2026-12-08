# %%

import mlflow
import numpy as np
import sys
from pathlib import Path

project_root = Path.cwd()
while project_root != project_root.parent and not (project_root / "pyproject.toml").exists():
    project_root = project_root.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from src.evaluation.ranking_metrics import (
    ranking_metrics_at_5_percent
)

# %%

def evaluate_model(model, X_test, y_test, split, threshold=0.5):
    if mlflow.active_run() is None:
        raise RuntimeError("A avaliação deve ocorrer dentro de mlflow.start_run().")

    probabilities = model.predict_proba(X_test)
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        f"{split}_positive_rate": float(np.asarray(y_test).mean()),
        f"{split}_threshold": float(threshold),
        f"{split}_average_precision": average_precision_score(y_test, probabilities, average="macro"),
        f"{split}_precision": precision_score(y_test, predictions, average="macro", zero_division = 0),
        f"{split}_recall": recall_score(y_test, predictions, average="macro", zero_division = 0),
        f"{split}_f1": f1_score(y_test, predictions, average="macro", zero_division = 0),
    }

    for index, label in enumerate(y_test.columns):
        ranking = ranking_metrics_at_5_percent(
            y_test.iloc[:, index],
            probabilities[:, index],
        )
        for name, value in ranking.items():
            metrics[f"{split}_{label}_{name}"] = float(value)

    mlflow.log_metrics(metrics)
    return metrics

# %%

def evaluate_candidates(
    candidates, X_test, y_test, threshold=0.5, split="test"
):
    if mlflow.active_run() is None:
        raise RuntimeError("A avaliação deve ocorrer dentro de mlflow.start_run().")

    results = {}
    for name, run_id in candidates.items():

        model_uri = f"runs:/{run_id['run_id']}/model"
        model = mlflow.sklearn.load_model(model_uri)

        with mlflow.start_run(run_name=f"evaluation_{name}", nested=True):
            mlflow.log_params({
                "model": name,
                "split": split,
                "threshold": threshold,
            })

            print(f"Avaliando {name}...")
            metrics = evaluate_model(
                model, X_test, y_test, split, threshold
            )
        results[name] = metrics

    print(f"\nModelo: {name} | Conjunto: {split}")
    print(metrics)

    return results

# %%
