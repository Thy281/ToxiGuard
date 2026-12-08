# %%

import mlflow
import sys
from pathlib import Path

project_root = Path.cwd()
while project_root != project_root.parent and not (project_root / "pyproject.toml").exists():
    project_root = project_root.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.evaluation.evaluation import evaluate_candidates
from toxiguard.modeling.pipeline import load_dataset, split_dataset

# %%

def main():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    experiment = mlflow.get_experiment_by_name("ToxiGuard")
    if experiment is None:
        raise RuntimeError("Experimento 'ToxiGuard' não encontrado no MLflow.")

    candidates = {}
    for name in ("LogisticRegression_none", "LogisticRegression_over"):
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"attributes.status = 'FINISHED' AND tags.mlflow.runName = '{name}'",
            order_by=["start_time DESC"],
            output_format="list",
        )
        run = next((run for run in runs if "cv_AP" in run.data.metrics), None)
        if run is None:
            raise RuntimeError(f"Treinamento concluído não encontrado: {name}")
        candidates[name] = {"run_id": run.info.run_id}

    df = load_dataset()
    _, X_test, _, y_test = split_dataset(df)

    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name="avaliacao_candidatos"):
        metrics = evaluate_candidates(candidates, X_test, y_test)

    for name, values in metrics.items():
        print(f"\n{name}")
        for metric, value in values.items():
            print(f"{metric}: {value:.6f}")
    return metrics


if __name__ == "__main__":
    metrics = main()

# %%
