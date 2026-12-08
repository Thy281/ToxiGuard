# ToxiGuard

**Multilabel toxic-comment classification with NLP, TF-IDF and MLflow experiment tracking.**

[Português](README.md) · English

ToxiGuard explores six toxicity categories and prioritizes comments for human review. It includes exploratory data analysis, English text cleaning, model comparison and ranking evaluation with a 5% review budget per category.

## Key results

| Candidate | Macro AP | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| LogisticRegression_none | **0.618443** | 0.392202 | **0.842998** | 0.507762 |
| LogisticRegression_over | 0.618011 | **0.396680** | 0.836504 | **0.511358** |

Test results use a 0.5 threshold for precision, recall and F1; AP uses probability scores. `none` means no resampling, not no class weighting: logistic regression uses `class_weight="balanced"`.

For `over`, toxic precision in the top 5% reaches **95.18%**. Both candidates capture **91.89%** of threats within their top 5%, but threat precision is only **4.26%**. High coverage does not imply few false positives. The [detailed evaluation report in Portuguese](src/evaluation/reports/evaluate.md) includes category-level metrics and evaluation run IDs.

## Dataset and task

Local EDA artifacts contain **159,571 comments**, six binary labels and no missing values in the original columns. A comment may have multiple positive labels or none.

| Original label | Pipeline column | Positives | Prevalence |
| --- | --- | ---: | ---: |
| toxic | toxico | 15,294 | 9.584% |
| severe_toxic | toxico_severo | 1,595 | 1.000% |
| obscene | obsceno | 8,449 | 5.295% |
| threat | ameaca | 478 | 0.300% |
| insult | insulto | 7,877 | 4.936% |
| identity_hate | odio_identitario | 1,405 | 0.880% |

Comments remain **in English**. Column names are renamed to Portuguese; comments are not translated. Confirm the external dataset source and license before redistribution: the local code expects a CSV but does not download it or record its provenance.

## Exploratory data analysis

### Label imbalance and comment length

![Label prevalence and distribution of words per comment](artifacts/exploration/overview.png)

General toxicity is much more frequent than threats. Comment lengths have a long tail; histogram frequencies use a logarithmic scale. Original figure captions are in Portuguese.

### Label co-occurrence

![Heatmap of label co-occurrence counts](artifacts/exploration/cooccurrence.png)

Labels are not mutually exclusive: 7,926 comments are both `toxic` and `obscene`. Values are counts, not correlations.

### Cleaning effects

![Text lengths before and after cleaning](artifacts/exploration/cleaning/cleaning_comparison.png)

Cleaning applies tokenization, lowercasing, English stopword removal, non-alphabetic token removal, accent normalization and English stemming. Original text is retained. Quality artifacts show **92 empty cleaned texts** and 157,075 distinct cleaned texts. The training loader does not automatically remove these records.

Existing figures were produced by [01_exploration.py](notebooks/01_exploration.py) and [02_exploration.py](notebooks/02_exploration.py), cell-based Python scripts that can also run from a terminal.

## Modeling workflow

```mermaid
flowchart TD
    A[Original CSV] --> B[English text cleaning]
    B --> C[Original and cleaned text]
    C --> D[Random split: 80% training and 20% test]
    D --> E[Five-fold GridSearchCV on training data]
    E --> F[TF-IDF: up to 10,000 features and 1–2 grams]
    F --> G[OneVsRest: one estimator per label]
    G --> H[No sampling, oversampling or undersampling]
    H --> I[Classifier]
    I --> J[Select best configuration by AP]
    J --> K[Store pipeline and CV results in MLflow]
    K --> L[Evaluate two candidates on test data]
    L --> M[Macro metrics and per-label top-5% ranking]
```

- **Classifiers:** LogisticRegression, RandomForestClassifier and MultinomialNB.
- **Comparison:** three sampling strategies per family, nine combinations overall.
- **Validation:** five-fold KFold, shuffle and seed 42; Average Precision determines the best configuration.
- **Separation:** TF-IDF is fitted inside each fold; resampling takes place inside each label's binary estimator. Test data is not resampled.
- **Tracking:** parameters, CV means and standard deviations, search results and fitted pipelines are logged to MLflow.
- **Ranking:** probability sorting per label, selection of `ceil(N × 0.05)`, and calculation of precision, recall and lift. Ranking does not depend on the 0.5 threshold.

## Project layout

```text
ToxiGuard/
├── notebooks/                       Original and post-cleaning EDA
├── artifacts/exploration/            Figures and CSV summaries
├── data/
│   ├── raw/                         Original input
│   ├── interim/                     Cleaning output
│   └── processed/                   Training input CSV
├── src/toxiguard/
│   ├── cleaning/cleaning.py          Cleaning and column mapping
│   ├── features/text_features.py    Reusable TF-IDF
│   └── modeling/                    Pipeline, search and training
├── src/evaluation/
│   ├── evaluation.py               Evaluation and metric logging
│   ├── ranking_metrics.py           Top-5% ranking metrics
│   ├── run_evaluation.py            Two-candidate evaluation runner
│   └── reports/evaluate.md          Interpretation report
├── pyproject.toml
└── requirements.txt
```

## Running locally

Run commands from the repository root. The declared runtime is **Python 3.11** (`>=3.11,<3.12`).

### 1. Environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Dependencies are pinned in [requirements.txt](requirements.txt). Installed libraries are not necessarily implemented models: XGBoost, LightGBM, CatBoost and Optuna are listed but are not used by the current grid search.

### 2. Input, EDA and cleaning

Provide `data/raw/train.csv` containing `id`, `comment_text` and the six original label columns listed above.

```bash
python notebooks/01_exploration.py
python -m toxiguard.cleaning.cleaning
mkdir -p data/processed
cp data/interim/train.csv data/processed/train.csv
python notebooks/02_exploration.py
```

The copy is explicit because cleaning writes to `interim`, whereas post-cleaning EDA and training read from `processed`. The `cp` command replaces an existing destination. It does not translate comments.

### 3. MLflow

In another terminal, activate the environment and run from the repository root:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open [local MLflow](http://127.0.0.1:5000). The database stores metadata; saved model artifacts must also be available. The database alone is insufficient to load a model.

### 4. Training

```bash
python -m toxiguard.modeling.training
```

This runs the grid searches for all nine combinations and may require significant time and memory. Do not rerun training just to evaluate saved models.

### 5. Candidate evaluation

```bash
python src/evaluation/run_evaluation.py
```

The runner finds the latest completed training runs with CV metrics for `LogisticRegression_none` and `LogisticRegression_over` in the `ToxiGuard` experiment, reconstructs the deterministic split and evaluates them. Metrics are returned, printed and logged to MLflow. The Markdown report is a documentation snapshot; do not assume automatic regeneration without checking the runner.

## Limitations and next steps

- Test results informed candidate selection, so this set is not an independent confirmation after selection.
- Random splitting and KFold do not implement multilabel stratification or temporal evaluation.
- Oversampling does not win across every metric or label. Statistical significance has not been established.
- The inspected modules implement offline experiments, not a deployed API or automatic moderation application.
- Further work includes validation-based per-label thresholds, error analysis, calibration and independent-data evaluation when available.

Figures and metrics come from existing local artifacts and documented evaluations. Writing this README did not run new training. See the [evaluation report](src/evaluation/reports/evaluate.md) for the full analysis.
