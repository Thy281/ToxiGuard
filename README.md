# ToxiGuard

**Classificação multilabel de comentários tóxicos com NLP, TF-IDF e rastreamento de experimentos no MLflow.**

## Idiomas / Languages

- **Português:** documentação nesta página.
- **English:** read the full documentation in [English](README.en.md).

ToxiGuard investiga como identificar seis tipos de toxicidade e priorizar comentários para revisão humana. O projeto cobre análise exploratória, limpeza de texto, comparação de modelos e avaliação de rankings sob um orçamento de revisão de 5% por categoria.

## Resultados em destaque

| Candidato | AP macro | Precision macro | Recall macro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| LogisticRegression_none | **0,618443** | 0,392202 | **0,842998** | 0,507762 |
| LogisticRegression_over | 0,618011 | **0,396680** | 0,836504 | **0,511358** |

Resultados no teste, com threshold 0,5 para precision, recall e F1. AP usa as probabilidades. `none` indica ausência de reamostragem, não ausência de pesos de classe: a regressão logística utiliza `class_weight="balanced"`.

No top 5% do `over`, a precision de tóxico chega a **95,18%**. Para ameaça, os dois candidatos capturam **91,89%** dos positivos, mas com precision de **4,26%**: boa cobertura não significa poucos falsos positivos. Consulte o [relatório detalhado](src/evaluation/reports/evaluate.md), com resultados por categoria e IDs das avaliações.

## Dados e problema

O EDA local registra **159.571 comentários**, seis rótulos binários e nenhum valor ausente nas colunas originais. Um comentário pode pertencer a várias categorias ou a nenhuma.

| Rótulo original | Coluna no pipeline | Positivos | Prevalência |
| --- | --- | ---: | ---: |
| toxic | toxico | 15.294 | 9,584% |
| severe_toxic | toxico_severo | 1.595 | 1,000% |
| obscene | obsceno | 8.449 | 5,295% |
| threat | ameaca | 478 | 0,300% |
| insult | insulto | 7.877 | 4,936% |
| identity_hate | odio_identitario | 1.405 | 0,880% |

Os comentários permanecem **em inglês**; apenas os nomes das colunas são convertidos para português. A origem externa e a licença do dataset devem ser confirmadas antes de redistribuí-lo: o código local espera um CSV, mas não implementa download ou registra sua proveniência.

## Análise exploratória

### Desbalanceamento e comprimento dos textos

![Prevalência dos seis rótulos e distribuição de palavras por comentário](artifacts/exploration/overview.png)

Toxicidade geral é muito mais frequente que ameaça. A distribuição de comprimento possui cauda longa; o eixo de frequência do histograma é logarítmico.

### Coocorrência dos rótulos

![Mapa de calor das contagens de coocorrência](artifacts/exploration/cooccurrence.png)

Os rótulos não são mutuamente exclusivos. Por exemplo, 7.926 comentários têm simultaneamente `toxic` e `obscene`. O gráfico mostra contagens, não correlações.

### Efeito da limpeza

![Comparação dos comprimentos antes e depois da limpeza](artifacts/exploration/cleaning/cleaning_comparison.png)

A limpeza aplica tokenização, minúsculas, remoção de stopwords inglesas e tokens não alfabéticos, normalização de acentos e stemming em inglês. O texto original é preservado. O relatório de qualidade identifica **92 textos vazios após a limpeza** e 157.075 textos limpos distintos; esses registros não são automaticamente removidos pelo carregador de treino.

Figuras existentes geradas por [01_exploration.py](notebooks/01_exploration.py) e [02_exploration.py](notebooks/02_exploration.py). Os scripts utilizam células `# %%` e também podem ser executados como scripts.

## Pipeline de modelagem

```mermaid
flowchart TD
    A[CSV original] --> B[Limpeza em inglês]
    B --> C[CSV com texto original e texto_limpo]
    C --> D[Split aleatório 80% treino e 20% teste]
    D --> E[GridSearchCV no treino: 5 folds]
    E --> F[TF-IDF: até 10.000 features e n-grams 1–2]
    F --> G[OneVsRest: um estimador por categoria]
    G --> H[Sem sampling, oversampling ou undersampling]
    H --> I[Classificador]
    I --> J[Melhor configuração por AP]
    J --> K[Modelo e resultados de CV no MLflow]
    K --> L[Avaliação dos dois candidatos no teste]
    L --> M[Métricas macro e ranking top 5% por categoria]
```

- **Modelos:** LogisticRegression, RandomForestClassifier e MultinomialNB.
- **Comparação:** três estratégias de sampling por família, totalizando nove combinações.
- **Validação:** KFold com cinco folds, shuffle e semente 42; seleção por Average Precision.
- **Separação:** TF-IDF é ajustado dentro de cada fold; samplers ficam dentro do estimador binário de cada rótulo. O teste não é reamostrado.
- **Rastreamento:** parâmetros, médias/desvios de CV, tabela da busca e pipeline ajustado são registrados no MLflow.
- **Ranking:** ordenação das probabilidades por categoria, seleção de `ceil(N × 0,05)` e cálculo de precision, recall e lift. Não depende do corte 0,5.

## Estrutura

```text
ToxiGuard/
├── notebooks/                       EDA original e pós-limpeza
├── artifacts/exploration/            Figuras e resumos CSV
├── data/
│   ├── raw/                         Entrada original
│   ├── interim/                     Saída da limpeza
│   └── processed/                   CSV consumido pelo treino
├── src/toxiguard/
│   ├── cleaning/cleaning.py          Limpeza e renomeação
│   ├── features/text_features.py    TF-IDF reutilizável
│   └── modeling/                    Pipeline, busca e treinamento
├── src/evaluation/
│   ├── evaluation.py               Avaliação e registro de métricas
│   ├── ranking_metrics.py           Métricas no top 5%
│   ├── run_evaluation.py            Executor dos dois candidatos
│   └── reports/evaluate.md          Relatório interpretativo
├── pyproject.toml
└── requirements.txt
```

## Execução local

Execute os comandos a partir da raiz do repositório. O projeto declara **Python 3.11** (`>=3.11,<3.12`).

### 1. Ambiente

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

As dependências estão fixadas em [requirements.txt](requirements.txt). Bibliotecas instaladas não equivalem a modelos implementados: XGBoost, LightGBM, CatBoost e Optuna estão listados, mas não fazem parte da busca atual.

### 2. Dados, EDA e limpeza

Disponibilize `data/raw/train.csv` com `id`, `comment_text` e os seis rótulos originais da tabela acima.

```bash
python notebooks/01_exploration.py
python -m toxiguard.cleaning.cleaning
mkdir -p data/processed
cp data/interim/train.csv data/processed/train.csv
python notebooks/02_exploration.py
```

A cópia é uma etapa explícita: a limpeza escreve em `interim`, enquanto o segundo EDA e o treino leem de `processed`. O comando `cp` substitui o destino, caso já exista. Nenhuma tradução dos comentários é realizada.

### 3. MLflow

Em outro terminal, com o ambiente ativo e na raiz:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Interface: [MLflow local](http://127.0.0.1:5000). O banco guarda metadados; os artefatos dos modelos também precisam estar disponíveis. Apenas o banco não basta para carregar um modelo.

### 4. Treinamento

```bash
python -m toxiguard.modeling.training
```

Esse comando executa a busca das nove combinações e pode consumir tempo e memória. Não é necessário repeti-lo para avaliar modelos já salvos.

### 5. Avaliação dos candidatos

```bash
python src/evaluation/run_evaluation.py
```

O executor busca as últimas runs concluídas com métricas de CV de `LogisticRegression_none` e `LogisticRegression_over` no experimento `ToxiGuard`, recria o split determinístico e chama a avaliação. Retorna e imprime as métricas, além de registrá-las no MLflow. O relatório Markdown é uma síntese documental; não assuma atualização automática sem conferir o executor.

## Limitações e próximos passos

- Os candidatos foram comparados no teste; ele influenciou a seleção e não constitui confirmação independente posterior.
- A divisão usa KFold e split aleatório, sem estratificação multilabel ou avaliação temporal.
- O oversampling não vence em todas as métricas ou categorias; não há significância estatística calculada.
- Não há API ou aplicação de moderação implementada nos módulos analisados. O foco é experimentação offline, não bloqueio automático em produção.
- Próximas investigações: thresholds por categoria em validação, análise de erros, calibração e confirmação em dados independentes, se disponíveis.

Os números e as imagens deste README vêm dos artefatos locais e das avaliações documentadas; sua elaboração não executou novos treinamentos. Para detalhes, veja o [relatório de avaliação](src/evaluation/reports/evaluate.md).
