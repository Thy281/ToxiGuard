# ToxiGuard

Classificação multilabel de comentários em inglês com **TF-IDF, scikit-learn e MLflow**, voltada à priorização de revisão humana.

## Idiomas / Languages

**Português** · [English](README.en.md)

## Pipeline

Limpeza → split 80/20 → TF-IDF → OneVsRest → avaliação.

- Seis categorias: tóxico, tóxico severo, obsceno, ameaça, insulto e ódio identitário.
- Modelos: regressão logística, Random Forest e Naive Bayes.
- GridSearchCV com cinco folds e comparação sem sampling, com oversampling e undersampling.
- TF-IDF e sampling ajustados dentro dos folds; teste sem reamostragem.
- Métricas macro e precision, recall e lift no top 5% por categoria.

## EDA

159.571 comentários, forte desbalanceamento e rótulos sobrepostos.

![Prevalência dos rótulos e comprimento dos comentários](artifacts/exploration/overview.png)

<details>
<summary>Coocorrência e efeito da limpeza</summary>

![Coocorrência dos rótulos](artifacts/exploration/cooccurrence.png)

![Antes e depois da limpeza](artifacts/exploration/cleaning/cleaning_comparison.png)

</details>

## Resultados

Teste com threshold 0,5; AP calculada pelas probabilidades.

| LogisticRegression | AP macro | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| none | **0,6184** | 0,3922 | **0,8430** | 0,5078 |
| over | 0,6180 | **0,3967** | 0,8365 | **0,5114** |

No top 5%, o modelo over atinge **95,18% de precision para tóxico**. Ambos capturam **91,89% das ameaças**, com precision de 4,26%.

O teste ajudou na seleção dos candidatos; não é uma confirmação independente posterior. [Análise completa e métricas por categoria](src/evaluation/reports/evaluate.md).

### Como funciona a avaliação e o top 5%

A avaliação carrega os modelos já treinados e compara suas previsões com os rótulos reais do teste, sem treinar novamente. Precision, recall e F1 usam o corte de probabilidade 0,5; a média macro dá o mesmo peso às seis categorias.

O **top 5%** representa uma fila prioritária de revisão: para cada categoria, os comentários são ordenados pela probabilidade prevista e apenas os 5% com maior pontuação são selecionados. Por exemplo, em 1.000 comentários, seriam revisados os 50 mais bem classificados para aquela categoria — não necessariamente comentários com probabilidade acima de 95%.

| Métrica | O que responde |
| --- | --- |
| Precision@5% | Dos comentários selecionados, quantos realmente pertencem à categoria? |
| Recall@5% | De todos os positivos do teste, quantos foram encontrados nessa fila? |
| Lift@5% | Quantas vezes a fila concentra mais positivos que a proporção geral da categoria? |

O ranking usa probabilidades, independentemente do corte 0,5. As filas podem compartilhar comentários. Para ameaça, o recall de 91,89% mostra alta cobertura, mas a precision de 4,26% significa aproximadamente quatro ameaças reais a cada 100 comentários revisados. Por isso, o resultado é mais útil para **priorização humana** do que como justificativa isolada para bloqueio automático.

## Executar

Python **3.11**, comandos na raiz. Disponibilize o CSV original em data/raw/train.csv com id, comment_text e os seis rótulos originais. A origem e a licença dos dados não estão registradas no código.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m toxiguard.cleaning.cleaning
mkdir -p data/processed
cp data/interim/train.csv data/processed/train.csv
~~~

A cópia conecta a saída da limpeza à entrada do treino e substitui o destino, se existir. Os comentários não são traduzidos.

Em outro terminal com o ambiente ativo:

~~~bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
~~~

~~~bash
python -m toxiguard.modeling.training
python src/evaluation/run_evaluation.py
~~~

O treino executa nove combinações. A avaliação reutiliza os modelos none e over salvos no MLflow; exige banco e artefatos disponíveis.

## API de predição

A API recebe comentários em inglês e retorna probabilidades das seis categorias, **sem retreinar**. [predict.py](src/toxiguard/inference/predict.py) reutiliza a limpeza e o pipeline salvo; [main.py](src/toxiguard/api/main.py) valida os pedidos e carrega o modelo uma vez ao iniciar.

Com o ambiente ativo, MLflow na porta 5000 e os artefatos disponíveis:

```bash
python -m uvicorn toxiguard.api.main:app --host 127.0.0.1 --port 8000
```

Abra o [Swagger](http://127.0.0.1:8000/docs), selecione **POST /predict → Try it out**, informe o JSON e clique em **Execute**:

```json
{
  "comentarios": ["Thank you for your help", "You are an idiot"]
}
```

A resposta contém `resultados`, na mesma ordem da entrada. Cada item possui seis probabilidades que não precisam somar 1, pois os rótulos podem coexistir. São aceitos de 1 a 100 comentários; entradas inválidas ou textos vazios após a limpeza retornam `422`. A rota raiz `/` não foi criada; use `/docs` para testar.

O modelo padrão é **LogisticRegression_over**, carregado diretamente da run `04dcdade27284aee9c38dab2d1f4058e`, não do Model Registry. Para trocar o modelo ou o servidor, defina antes de iniciar:

```bash
export TOXIGUARD_MODEL_URI="runs:/ID_DO_TREINAMENTO/model"
export MLFLOW_TRACKING_URI="http://127.0.0.1:5000"
```

A API é uma demonstração local sem autenticação. Retorna probabilidades, não decisões de bloqueio, métricas de avaliação ou ranking top 5%.

## Código

[EDA](notebooks/) · [Limpeza](src/toxiguard/cleaning/cleaning.py) · [Pipeline](src/toxiguard/modeling/pipeline.py) · [Treinamento](src/toxiguard/modeling/training.py) · [Avaliação](src/evaluation/run_evaluation.py)
