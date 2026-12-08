import os

import mlflow
import mlflow.sklearn

from toxiguard.cleaning.cleaning import clean_text
from toxiguard.modeling_1.pipeline_tfidf import labels

def load_model():
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    model_uri = os.getenv(
        "TOXIGUARD_MODEL_URI",
        "runs:/04dcdade27284aee9c38dab2d1f4058e/model",
    )
    mlflow.set_tracking_uri(tracking_uri)
    return mlflow.sklearn.load_model(model_uri)

def predict_comments(model, comments):
    cleaned_comments = [clean_text(comment) for comment in comments]
    if any(not text.strip() for text in cleaned_comments):
        raise ValueError("Um comentário ficou vazio após a limpeza. Envie texto em inglês com palavras válidas.")

    probabilities = model.predict_proba(cleaned_comments)
    results = []
    for row in probabilities:
        result = {}
        for label, probability in zip(labels, row):
            result[label] = float(probability)
        results.append(result)
    return results
