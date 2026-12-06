# %%
# Importa as bibliotecas. O backend Agg permite salvar gráficos sem abrir janelas.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

# %%
# Localiza a raiz do projeto tanto no script quanto na execução por células.
if "__file__" in globals():
    ROOT = Path(__file__).resolve().parents[1]
else:
    ROOT = next(
        path
        for path in (Path.cwd(), *Path.cwd().parents)
        if (path / "pyproject.toml").is_file()
    )

# %%
# Define a entrada limpa e a pasta dos relatórios, sem modificar o dataset.
INPUT = ROOT / "data" / "processed" / "train.csv"
OUTPUT = ROOT / "artifacts" / "exploration" / "cleaning"


# %%
# Confirma que o CSV produzido pela limpeza existe antes da leitura.
if not INPUT.is_file():
    raise FileNotFoundError(
        f"Arquivo não encontrado: {INPUT}. Execute a limpeza primeiro."
    )

# %%
# Carrega os dados preservando IDs como texto e campos vazios como strings vazias.
df = pd.read_csv(INPUT, dtype={"id": "string"}, keep_default_na=False)
# %%
# Define os rótulos em português e verifica as colunas necessárias.
labels = [
    "toxico", "toxico_severo", "obsceno", "ameaca", "insulto", "odio_identitario"
]
required = ["id", "texto_comentario", "texto_limpo", *labels]
missing = set(required) - set(df.columns)
if missing:
    raise ValueError(f"Colunas ausentes: {sorted(missing)}")

# %%
# Prepara a saída e identifica comentários que ficaram vazios após a limpeza.
OUTPUT.mkdir(parents=True, exist_ok=True)
original = df["texto_comentario"]
cleaned = df["texto_limpo"]
empty = cleaned.str.strip().eq("")

# %%
# Resume duplicatas, textos vazios, textos distintos e quantos foram modificados.
quality = pd.Series(
    {
        "linhas": len(df),
        "ids_duplicados": df["id"].duplicated().sum(),
        "originais_vazios": original.str.strip().eq("").sum(),
        "limpos_vazios": empty.sum(),
        "originais_distintos": original.nunique(),
        "limpos_distintos": cleaned.nunique(),
        "textos_modificados": original.ne(cleaned).sum(),
    },
    name="quantidade",
)
print("Qualidade após a limpeza:")
print(quality.to_string())
quality.to_csv(OUTPUT / "quality.csv", header=True)

# %%
# Compara caracteres e palavras separadas por espaços antes e depois da limpeza.
lengths = pd.DataFrame(
    {
        "caracteres_original": original.str.len(),
        "caracteres_limpo": cleaned.str.len(),
        "palavras_original": original.str.split().str.len(),
        "palavras_limpo": cleaned.str.split().str.len(),
    }
)
summary = lengths.describe(percentiles=[0.5, 0.9, 0.95, 0.99])
print("\nComprimentos antes e depois:")
print(summary.round(2).to_string())
summary.to_csv(OUTPUT / "lengths.csv")

# %%
# Mostra os dez primeiros comentários lado a lado com sua versão limpa.
examples = df[["id", "texto_comentario", "texto_limpo"]].head(10)
print("\nExemplos de limpeza:")
print(examples.to_string(index=False))
examples.to_csv(OUTPUT / "examples.csv", index=False)

# %%
# Conta textos limpos vazios por categoria. Um comentário pode ter vários rótulos.
empty_by_label = pd.DataFrame(
    {"total_positivo": df[labels].sum(), "vazios_positivos": df.loc[empty, labels].sum()}
)
print("\nTextos limpos vazios por rótulo:")
print(empty_by_label.to_string())
empty_by_label.to_csv(OUTPUT / "empty_by_label.csv")

# %%
# Compara os comprimentos em histogramas e salva a figura. O eixo de frequência usa escala logarítmica.
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
lengths[["caracteres_original", "caracteres_limpo"]].plot.hist(
    bins=60, alpha=0.5, logy=True, ax=axes[0]
)
lengths[["palavras_original", "palavras_limpo"]].plot.hist(
    bins=60, alpha=0.5, logy=True, ax=axes[1]
)
axes[0].set(xlabel="Caracteres", ylabel="Frequência (log)", title="Antes e depois")
axes[1].set(xlabel="Palavras separadas por espaços", ylabel="Frequência (log)", title="Antes e depois")
fig.tight_layout()
fig.savefig(OUTPUT / "cleaning_comparison.png", dpi=160)
plt.close(fig)

# %%
