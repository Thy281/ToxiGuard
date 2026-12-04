# %%
# Importa as bibliotecas usadas na análise. O backend Agg permite salvar gráficos sem abrir janelas.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# %%
# Define a raiz do projeto a partir deste arquivo e cria a pasta dos resultados, se necessário.
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "exploration"
OUTPUT.mkdir(parents=True, exist_ok=True)

# %%
# Carrega os comentários e define os seis rótulos. Cada rótulo deve conter apenas 0 (ausente) ou 1 (presente).
df = pd.read_csv(ROOT / "data" / "raw" / "train.csv")

labels = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

assert df[labels].isin([0, 1]).all().all()

# %%
# Verifica tipos, valores ausentes, valores únicos, duplicatas e textos vazios. Salva o resumo de qualidade em CSV.
quality = pd.DataFrame(
    {
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique": df.nunique(),
    }
)

quality.to_csv(OUTPUT / "data_quality.csv")

print("Dimensões:", df.shape)
print(quality.to_string())
print("Linhas duplicadas:", df.duplicated().sum())
print("IDs duplicados:", df["id"].duplicated().sum())
print("Textos duplicados:", df["comment_text"].duplicated().sum())
print("Textos vazios:", df["comment_text"].str.strip().eq("").sum())

# %%
# Conta os positivos de cada categoria e calcula sua porcentagem no dataset para identificar desbalanceamento.
prevalence = pd.DataFrame(
    {
        "positive": df[labels].sum(),
        "percent": df[labels].mean().mul(100),
    }
)
prevalence.to_csv(OUTPUT / "label_prevalence.csv")

print(prevalence.round(3).to_string())

# %%
# Soma os rótulos de cada comentário. Um mesmo texto pode pertencer a várias categorias; zero indica nenhum rótulo positivo.
label_count = df[labels].sum(axis=1)

print("Quantidade de rótulos por comentário:")
print(label_count.value_counts().sort_index().to_string())

# %%
# Mede o tamanho dos textos em caracteres e palavras separadas por espaços. Os percentis mostram limites que abrangem diferentes proporções dos comentários.
lengths = pd.DataFrame(
    {
        "characters": df["comment_text"].str.len(),
        "words": df["comment_text"].str.split().str.len(),
    }
)

print("Comprimento dos textos:")
print(lengths.describe(percentiles=[.5, .9, .95, .99]).round(2).to_string())

lengths.describe(percentiles=[.5, .9, .95, .99]).to_csv(OUTPUT / "text_lengths.csv")

# %%
# Conta quantos comentários possuem cada par de rótulos simultaneamente. Na diagonal está o total positivo de cada categoria.
cooccurrence = df[labels].T.dot(df[labels])
cooccurrence.to_csv(OUTPUT / "label_cooccurrence.csv")

# %%
# Gera e salva os gráficos de prevalência e tamanho dos textos. A frequência em escala log facilita visualizar contagens muito diferentes.
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
prevalence["percent"].sort_values().plot.barh(ax=axes[0], color="#287d8e")
axes[0].set(xlabel="Comentários (%)", title="Prevalência dos rótulos", ylabel="")

lengths["words"].plot.hist(bins=80, ax=axes[1], color="#287d8e", logy=True)
axes[1].set(
    xlabel="Palavras por comentário",
    ylabel="Frequência (escala log)",
    title="Distribuição do tamanho dos textos",
)

fig.tight_layout()
fig.savefig(OUTPUT / "overview.png", dpi=160)
plt.close(fig)

# %%
# Gera e salva o mapa de calor das coocorrências. Cada valor representa a quantidade de comentários com os dois rótulos.
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cooccurrence, annot=True, fmt="d", cmap="Blues", ax=ax)
ax.set_title("Coocorrência dos rótulos")

fig.tight_layout()
fig.savefig(OUTPUT / "cooccurrence.png", dpi=160)
plt.close(fig)

# %%
