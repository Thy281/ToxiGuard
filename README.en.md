# ToxiGuard

Multilabel classification of English comments with **TF-IDF, scikit-learn and MLflow**, focused on prioritizing human review.

## Languages / Idiomas

[Português](README.md) · **English**

## Pipeline

Cleaning → 80/20 split → TF-IDF → OneVsRest → evaluation.

- Six labels: toxic, severe toxic, obscene, threat, insult and identity hate.
- Models: logistic regression, Random Forest and Naive Bayes.
- Five-fold GridSearchCV comparing no sampling, oversampling and undersampling.
- TF-IDF and resampling fitted within folds; test data is not resampled.
- Macro metrics and per-label precision, recall and lift in the top 5%.

## EDA

159,571 comments, strong class imbalance and overlapping labels.

![Label prevalence and comment length](artifacts/exploration/overview.png)

<details>
<summary>Co-occurrence and cleaning effects</summary>

![Label co-occurrence](artifacts/exploration/cooccurrence.png)

![Before and after cleaning](artifacts/exploration/cleaning/cleaning_comparison.png)

</details>

## Results

Test results at threshold 0.5; AP uses probability scores.

| LogisticRegression | Macro AP | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| none | **0.6184** | 0.3922 | **0.8430** | 0.5078 |
| over | 0.6180 | **0.3967** | 0.8365 | **0.5114** |

Within the top 5%, over achieves **95.18% toxic precision**. Both models capture **91.89% of threats**, with 4.26% precision.

Test results informed candidate selection; this is not an independent post-selection assessment. [Full analysis and per-label metrics, in Portuguese](src/evaluation/reports/evaluate.md).

### Evaluation and the top 5%

Evaluation loads already-trained models and compares predictions against the test labels without retraining. Precision, recall and F1 use a probability threshold of 0.5; macro averaging gives equal weight to all six labels.

The **top 5%** is a priority review queue: comments are sorted by predicted probability separately for each label, and only the highest-scoring 5% are selected. For example, out of 1,000 comments, reviewers would inspect the top 50 for that label. This does not mean selecting comments with probabilities above 95%.

| Metric | Question answered |
| --- | --- |
| Precision@5% | How many selected comments actually belong to the label? |
| Recall@5% | How many of all test positives are captured in this queue? |
| Lift@5% | How many times more concentrated are positives compared with the label baseline? |

Ranking uses probability scores independently of the 0.5 threshold. Queues may contain overlapping comments. For threats, 91.89% recall indicates high coverage, but 4.26% precision means roughly four actual threats per 100 reviewed comments. These results support **human-review prioritization**, rather than independently justifying automatic blocking.

## Run locally

Use Python **3.11** and run from the repository root. Provide data/raw/train.csv with id, comment_text and the six original labels. Dataset source and license are not recorded in the code.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m toxiguard.cleaning.cleaning
mkdir -p data/processed
cp data/interim/train.csv data/processed/train.csv
~~~

The copy connects cleaning output to training input and replaces an existing destination. Comments are not translated.

In another terminal with the environment activated:

~~~bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
~~~

~~~bash
python -m toxiguard.modeling.training
python src/evaluation/run_evaluation.py
~~~

Training runs nine combinations. Evaluation reuses the saved none and over models; both MLflow metadata and model artifacts must be available.

## Code

[EDA](notebooks/) · [Cleaning](src/toxiguard/cleaning/cleaning.py) · [Pipeline](src/toxiguard/modeling/pipeline.py) · [Training](src/toxiguard/modeling/training.py) · [Evaluation](src/evaluation/run_evaluation.py)
