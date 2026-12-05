# %%

from pathlib import Path
import joblib
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

if "__file__" in globals():
    ROOT = Path(__file__).resolve().parents[3]
else:
    ROOT = next(
        path
        for path in (Path.cwd(), *Path.cwd().parents)
        if (path / "pyproject.toml").is_file()
    )
INPUT = ROOT / "data" / "interim" / "train.csv"
OUTPUT = ROOT / "data" / "processed" / "tfidf.npz"

def tf_idf(textos=None, vectorizer=None, max_features=10000, ngram_range=(1, 2)):
    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
        if textos is None:
            return vectorizer
        features = vectorizer.fit_transform(textos)
    else:
        if textos is None:
            return vectorizer
        features = vectorizer.transform(textos)

    return features, vectorizer


def save(features, vectorizer, output=OUTPUT):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_npz(output, features)
    joblib.dump(vectorizer, output.with_suffix(".joblib"))

# %%
