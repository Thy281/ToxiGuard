# %%
# Importa as bibliotecas para leitura, divisão dos dados, TF-IDF e classificação multilabel.
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from toxiguard.features.text_features import tf_idf

# %%
# Localiza a raiz do projeto na execução como script ou por células.
if "__file__" in globals():
    ROOT = Path(__file__).resolve().parents[3]
else:
    ROOT = next(
        path for path in (Path.cwd(), *Path.cwd().parents)
        if (path / "pyproject.toml").is_file()
    )

# %%
# Define o CSV de entrada e as seis categorias que o modelo aprenderá a prever.
INPUT = ROOT / "data" / "processed" / "train.csv"

labels = [
    "toxico",
    "toxico_severo",
    "obsceno",
    "ameaca",
    "insulto",
    "odio_identitario"
]

# %%
# Lê o dataset e verifica as colunas obrigatórias e os rótulos binários.
def load_dataset(input_path=INPUT):
    df = pd.read_csv(input_path, dtype={"id": "string"}, keep_default_na=False)
    missing = set(["texto_limpo", *labels]) - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes: {sorted(missing)}")
    if not df[labels].isin([0, 1]).all().all():
        raise ValueError("Os rótulos devem conter apenas 0 ou 1.")
    return df

# %%
# Separa os textos e seus rótulos em 80% treino e 20% teste por padrão, antes do TF-IDF.
def split_dataset(df, test_size=0.2, random_state=42):
    X = df["texto_limpo"]
    y = df[labels]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    return X_train, X_test, y_train, y_test

# %%
# Encadeia TF-IDF e um classificador por rótulo. Cada fold aprende seu próprio vocabulário.
def create_pipeline(model, sampling=None):
    steps = []

    if sampling == "over":
        steps.append((
            "sampler",
            RandomOverSampler(sampling_strategy=0.2, random_state=42)
        ))

    elif sampling == "under":
        steps.append((
            "sampler",
            RandomUnderSampler(sampling_strategy=0.2, random_state=42)
        ))

    elif sampling is not None:
        raise ValueError("sampling deve ser None, 'over' ou 'under'.")
    
    steps.append(("classifier", model))

    return Pipeline(steps=[
        ("tfidf", tf_idf()),
        ("model", OneVsRestClassifier(SamplingPipeline(steps=steps), n_jobs=1)),
    ])

# %%
# Define os modelos e as combinações de hiperparâmetros. estimator indica o modelo dentro do OneVsRestClassifier.
def get_models():
    return {
        "LogisticRegression": {
            "model": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
            "params": {"model__estimator__classifier__C": [0.1, 1, 10]},
        },
        "RandomForest": {
            "model": RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=1),
            "params": {
                "model__estimator__classifier__n_estimators": [100, 200],
                "model__estimator__classifier__max_depth": [10, 20],
            },
        },
        "MultinomialNB": {
            "model": MultinomialNB(),
            "params": {"model__estimator__classifier__alpha": [0.1, 0.5, 1.0]},
        },
    }


# %%
# Configura a busca com validação cruzada apenas no treino. A média macro dá o mesmo peso a cada rótulo. AP escolhe o melhor ajuste.
def create_grid_search(model, params, n_splits=5, sampling=None):
    return GridSearchCV(
        estimator=create_pipeline(model, sampling=sampling),
        param_grid=params,
        scoring={"AP": "average_precision", "F1": "f1_macro", "Recall": "recall_macro", "Precision": "precision_macro"},
        refit="AP",
        cv=KFold(n_splits=n_splits, shuffle=True, random_state=42),
        n_jobs=2,
        verbose=2,
        error_score="raise",
    )

# %%
