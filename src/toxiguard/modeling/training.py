# %%
# Importa o rastreamento de experimentos e as funções do pipeline.
import mlflow
import mlflow.sklearn
import pandas as pd

from toxiguard.modeling.pipeline import (
    create_grid_search,
    get_models,
    load_dataset,
    split_dataset,
)

# %%
# Treina apenas com os dados de treino e registra uma run para cada modelo.
def train_models(X_train, y_train, tracking_uri="http://127.0.0.1:5000", experiment_name="ToxiGuard", n_splits=5):
    if tracking_uri is not None:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    models = get_models() 
    results = {}

    for name, config in models.items():
        for sampling in [None, "over", "under"]:
            run_name = f"{name}_{sampling or 'none'}"

            with mlflow.start_run(run_name=run_name) as run:
                grid = create_grid_search(
                    config["model"],
                    config["params"],
                    n_splits=n_splits,
                    sampling=sampling,
                )

                mlflow.log_params({
                    "model": name,
                    "train_rows": len(X_train),
                    "n_splits": n_splits,
                    "refit": "AP",
                    "sampling": sampling or "none",
                })

                # Cada fold ajusta seu próprio TF-IDF, sem acessar o conjunto de teste.
                grid.fit(X_train, y_train)
                mlflow.log_params(grid.best_params_)

                # Registra média e desvio das métricas do candidato escolhido por AP.
                for metric in ("AP", "F1", "Recall", "Precision"):
                    mlflow.log_metrics({
                        f"cv_{metric}": float(grid.cv_results_[f"mean_test_{metric}"][grid.best_index_]),
                        f"cv_{metric}_std": float(grid.cv_results_[f"std_test_{metric}"][grid.best_index_]),
                    })

                # Salva a busca completa e o pipeline reajustado em todo o treino.
                mlflow.log_table(
                    pd.DataFrame(grid.cv_results_),
                    "cv_results.json"
                )

                mlflow.sklearn.log_model(
                    sk_model=grid.best_estimator_,
                    name="model",
                    serialization_format= "cloudpickle"
                )

                results[run_name] = {
                    "grid": grid,
                    "run_id": run.info.run_id
                }

                print(f"{run_name}: AP de validação = {grid.best_score_:.4f}")

    return results

# %%
# Carrega e divide os dados; o teste fica reservado para avaliação posterior.
def main(tracking_uri="http://127.0.0.1:5000", experiment_name="ToxiGuard"):
    df = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(df)

    print(f"Dataset: {df.shape[0]} linhas e {df.shape[1]} colunas")
    print(f"Treino: {len(X_train)} comentários")
    print(f"Teste: {len(X_test)} comentários")
    return train_models(
        X_train,
        y_train,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
    )

if __name__ == "__main__":
    results = main()
# %%
