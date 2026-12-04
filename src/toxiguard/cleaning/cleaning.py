# %%
# Importa as bibliotecas para trabalhar com caminhos e tabelas.
from pathlib import Path
import unicodedata

import pandas as pd
from nltk.stem import SnowballStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# %%
# Define a raiz do projeto e os caminhos de entrada (raw) e saída (interim).
ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "data" / "raw" / "train.csv"
OUTPUT = ROOT / "data" / "interim" / "train.csv"

# %%
# Mapeia os nomes das colunas para português, sem traduzir os textos dos comentários.
COLUMN_NAMES = {
    "id": "id",
    "comment_text": "texto_comentario",
    "toxic": "toxico",
    "severe_toxic": "toxico_severo",
    "obscene": "obsceno",
    "threat": "ameaca",
    "insult": "insulto",
    "identity_hate": "odio_identitario",
}

# %%
# Configura stopwords e radicalização em inglês, idioma dos comentários do dataset.
STOPWORDS = frozenset(ENGLISH_STOP_WORDS)
STEMMER = SnowballStemmer("english")

# %%
# Separa palavras e pontuação, padroniza maiúsculas e remove stopwords e tokens não alfabéticos.
# Remove acentos, reduz as palavras ao radical e retorna os tokens unidos por espaços.
def clean_text(texto):
    clean_tokens = []

    for token in wordpunct_tokenize(texto):
        token = token.lower()

        if token in STOPWORDS or not token.isalpha():
            continue

        token = "".join(
            caractere
            for caractere in unicodedata.normalize("NFD", token)
            if not unicodedata.combining(caractere)
        )
        clean_tokens.append(STEMMER.stem(token))

    return " ".join(clean_tokens)

# %%
# Lê o raw, renomeia as colunas e cria o texto limpo sem substituir o original.
# Salva o CSV no interim sem o índice do pandas e sem modificar o arquivo raw.
def main():
    df = pd.read_csv(INPUT, dtype={"id": "string"})
    df = df.rename(columns=COLUMN_NAMES, errors="raise")
    df["texto_limpo"] = df["texto_comentario"].map(clean_text)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

# %%
# Executa a rotina ao rodar o arquivo como script, mas não ao importá-lo como módulo.
if __name__ == "__main__":
    main()


# %%
