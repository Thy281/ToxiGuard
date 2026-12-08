# Avaliação dos candidatos — ToxiGuard

## 1. Resumo executivo

Foram comparados dois pipelines já treinados: **LogisticRegression_none** e **LogisticRegression_over**. Esta etapa apenas gera previsões e calcula métricas; não reajusta os modelos.

**Resultado principal:** os candidatos são próximos. O `none` tem maior Average Precision e recall macro; o `over` tem maior precision e F1 macro no threshold 0,5. No ranking dos 5% prioritários, a vantagem depende da categoria.

| Objetivo | Candidato com melhor resultado observado |
| --- | --- |
| Average Precision macro | `none` — 0,618443 |
| Recall macro no corte 0,5 | `none` — 84,30% |
| F1 macro no corte 0,5 | `over` — 51,14% |
| Precision macro no corte 0,5 | `over` — 39,67% |
| Ranking top 5% | Sem vencedor único por categoria |

As diferenças são descritivas: não foram calculados intervalos de confiança nem testes de significância.

## 2. Origem e configuração

O executor é [run_evaluation.py](../run_evaluation.py), que chama [evaluation.py](../evaluation.py). As métricas de priorização são calculadas por [ranking_metrics.py](../ranking_metrics.py).

| Item | Configuração |
| --- | --- |
| Problema | Classificação multilabel: um comentário pode ter várias categorias |
| Categorias | Tóxico, tóxico severo, obsceno, ameaça, insulto e ódio identitário |
| Conjunto | Teste da divisão existente, com 20% dos registros e `random_state=42` |
| Threshold | 0,5 para transformar probabilidades em previsões binárias |
| Agregação geral | Macro: mesmo peso para cada categoria |
| Ranking | Top 5% calculado separadamente em cada categoria |
| Taxa positiva | 3,6942% das combinações comentário–categoria; não é a porcentagem de comentários com qualquer toxicidade |
| `none` | Sem reamostragem; não significa ausência de pesos de classe |
| `over` | Com oversampling na etapa de treinamento; nenhuma reamostragem no teste |

```mermaid
flowchart TD
    A[Comentários de teste e rótulos verdadeiros] --> B[Pipeline já treinado]
    B --> C[Probabilidades para seis categorias]
    C --> D[Corte em 0,5]
    D --> E[Precision, Recall e F1 macro]
    C --> F[Average Precision macro]
    C --> G[Ordenação separada por categoria]
    G --> H[Selecionar os 5% com maior probabilidade]
    H --> I[Precision, Recall e Lift no top 5%]
    E --> J[Registro no MLflow]
    F --> J
    I --> J
```

## 3. Comparação das métricas gerais

| Métrica | LogisticRegression_none | LogisticRegression_over | Diferença over − none |
| --- | ---: | ---: | ---: |
| Average Precision macro | **0,618443** | 0,618011 | −0,000432 |
| Precision macro | 39,2202% | **39,6680%** | +0,4478 p.p. |
| Recall macro | **84,2998%** | 83,6504% | −0,6494 p.p. |
| F1 macro | 50,7762% | **51,1358%** | +0,3596 p.p. |

### Como interpretar

- **Average Precision:** resume a relação precision–recall ao variar o corte. Não representa acurácia nem depende apenas do threshold 0,5.
- **Precision:** entre as previsões positivas, qual proporção está correta, calculada por categoria e depois promediada.
- **Recall:** qual proporção dos positivos reais é encontrada, também na média entre categorias.
- **F1:** calculado por categoria e depois promediado. Não é necessariamente a média harmônica dos valores macro de precision e recall mostrados na tabela.

No corte atual, o `over` melhora levemente precision e F1, mas perde recall. A pequena vantagem do `none` em Average Precision não prova que ele será melhor em todos os cortes.

## 4. Ranking: o que significa olhar somente os 5% prioritários

Para cada categoria, todos os comentários são ordenados pela probabilidade prevista. A função seleciona `ceil(N × 0,05)` registros, arredondando para cima. Empates preservam a ordem original dos exemplos.

```mermaid
flowchart LR
    A[Todos os comentários] --> B[Ordenar pela probabilidade de ameaça]
    B --> C[Top 5%: fila prioritária]
    B --> D[Demais 95%]
    C --> E[Comparar com os rótulos reais]
    E --> F[Precisão da fila]
    E --> G[Cobertura das ameaças reais]
    E --> H[Concentração versus taxa de base]
```

| Métrica | Cálculo | Pergunta respondida |
| --- | --- | --- |
| Precision@5% | Positivos no top / tamanho do top | Quanto da fila selecionada é realmente positivo? |
| Recall@5% | Positivos no top / positivos em todo o teste | Quanto do problema total a fila captura? |
| Lift@5% | Precision@5% / taxa positiva da categoria | Quantas vezes a fila concentra mais positivos que a taxa de base? |

O ranking utiliza probabilidades, **não as previsões binárias do corte 0,5**. As filas de categorias diferentes podem compartilhar comentários; seis filas de 5% não equivalem necessariamente a 30% de comentários únicos.

## 5. Resultados completos do ranking

### 5.1 LogisticRegression_none

| Categoria | Precision@5% | Recall@5% | Lift@5% |
| --- | ---: | ---: | ---: |
| Tóxico | 94,7995% | 49,5092% | 9,9003× |
| Tóxico severo | 18,1704% | 90,3427% | 18,0657× |
| Obsceno | 82,8947% | 77,1429% | 15,4262× |
| Ameaça | 4,2607% | 91,8919% | 18,3755× |
| Insulto | 71,6165% | 70,8178% | 14,1614× |
| Ódio identitário | 15,7895% | 85,7143% | 17,1402× |

### 5.2 LogisticRegression_over

| Categoria | Precision@5% | Recall@5% | Lift@5% |
| --- | ---: | ---: | ---: |
| Tóxico | 95,1754% | 49,7055% | 9,9395× |
| Tóxico severo | 18,2331% | 90,6542% | 18,1280× |
| Obsceno | 82,6441% | 76,9096% | 15,3795× |
| Ameaça | 4,2607% | 91,8919% | 18,3755× |
| Insulto | 71,7419% | 70,9418% | 14,1861× |
| Ódio identitário | 15,6642% | 85,0340% | 17,0041× |

### 5.3 Comparação por categoria

Como o conjunto e o tamanho da fila são iguais entre os modelos, maior número de positivos no top melhora simultaneamente precision, recall e lift daquela categoria.

| Categoria | Melhor ranking observado | Ganho de Recall@5% sobre o outro |
| --- | --- | ---: |
| Tóxico | `over` | +0,1963 p.p. |
| Tóxico severo | `over` | +0,3115 p.p. |
| Obsceno | `none` | +0,2332 p.p. |
| Ameaça | Empate nas métricas | 0,0000 p.p. |
| Insulto | `over` | +0,1239 p.p. |
| Ódio identitário | `none` | +0,6803 p.p. |

Empate nas métricas não prova que os modelos selecionaram exatamente os mesmos comentários.

## 6. Leitura prática dos resultados

### Tóxico: fila muito precisa, cobertura parcial

Com `over`, aproximadamente 95 em cada 100 comentários da fila prioritária são realmente tóxicos. Porém, essa fila captura apenas 49,71% dos tóxicos existentes no teste. Alta precision no top não significa encontrar todos os casos.

### Ameaça: alta cobertura, baixa precision absoluta

Os dois modelos capturam 91,89% das ameaças reais no top 5%, com precision de 4,26%. Isso corresponde, aproximadamente, a quatro ameaças reais para cada 100 comentários revisados nessa fila.

O lift de 18,38× é alto porque ameaças são raras no conjunto. Portanto, **lift alto não significa que a maioria da fila seja positiva**. A taxa de base implícita, calculada como precision/lift, é aproximadamente 0,232% para ameaça.

### Ódio identitário: pequena vantagem do none

O `none` captura 85,71% dos positivos na fila, contra 85,03% do `over`. É a maior diferença de recall no ranking entre os candidatos, mas ainda inferior a um ponto percentual.

### Obsceno e insulto

As filas apresentam precision elevada em relação às categorias raras: cerca de 83% para obsceno e 72% para insulto. O `none` é ligeiramente melhor em obsceno; o `over`, em insulto.

## 7. Conclusão e limites da escolha

**Não há um vencedor universal.**

- Se o critério principal for **F1 macro com threshold 0,5**, o resultado observado favorece `over`.
- Se o critério principal for **Average Precision macro ou recall macro no corte atual**, favorece `none`.
- Para **triagem com orçamento de 5% por categoria**, a escolha depende da prioridade operacional: `over` lidera em tóxico, tóxico severo e insulto; `none`, em obsceno e ódio identitário; ameaça empata.

Antes de promover um modelo, é necessário definir qual erro custa mais e qual volume de revisão é viável. Ajustes de threshold devem ser feitos em validação, e a decisão final confirmada em dados ainda não usados para seleção. Como este teste está sendo usado para comparar candidatos, ele não deve ser apresentado como uma avaliação final independente da escolha.

Este relatório não mede calibração de probabilidades, latência, desempenho em dados futuros ou significância estatística. Também não inclui matrizes de confusão ou métricas por categoria no threshold 0,5, que não constam das métricas fornecidas.

## 8. Rastreabilidade e qualidade da evidência

Os resultados foram extraídos das métricas persistidas no banco local do MLflow para os IDs abaixo, sem novo treinamento ou nova inferência para elaborar este relatório. Essa consulta recuperou a saída truncada do `none` e evitou atribuir a ele valores do `over` presentes no trecho final copiado.

| Execução | Link local do MLflow |
| --- | --- |
| Avaliação do none | [ebfe47672d254d64888e84ea07d4404e](http://127.0.0.1:5000/#/experiments/0/runs/ebfe47672d254d64888e84ea07d4404e) |
| Avaliação do over | [2c10f0ea4d6048b085492b1d69e16203](http://127.0.0.1:5000/#/experiments/0/runs/2c10f0ea4d6048b085492b1d69e16203) |
| Execução agrupadora | [9590d1c7521c44ba85458c053d2b4451](http://127.0.0.1:5000/#/experiments/1/runs/9590d1c7521c44ba85458c053d2b4451) |

Os links exigem o servidor MLflow local na porta 5000. Os IDs acima são das avaliações, não dos treinamentos de origem. Percentuais e diferenças foram arredondados para apresentação; p.p. significa pontos percentuais.
