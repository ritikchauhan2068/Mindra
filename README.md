# Mindra – know what you're about to forget

Mindra predicts **which programming concepts a learner is likely to forget, and when**, so revision time goes where it helps most.
It is a complete project: data simulation → cleaning → feature engineering → model comparison and tuning → honest evaluation → a usable web app.

![Knowledge map](docs/screenshots/1-knowledge-map.png)

## Quick start
```bash
pip install -r requirements.txt        # if pip.exe is blocked on Windows:  python -m pip install -r requirements.txt
python app.py                          # open http://127.0.0.1:5000
python -m pytest                       # 16 tests
```
The trained model is included. If your scikit-learn version differs, the app retrains automatically on first start (about 10 seconds).
Docker: `docker build -t mindra . && docker run -p 8000:8000 mindra`.

## What the app does
| Page | Use it to |
|---|---|
| **Knowledge map** | See all 30 concepts as a heat map and drag the slider to look up to 60 days ahead. Click a tile to see why it is fading and what one revision would change. |
| **Check a concept** | Enter score, days since learning, revisions and study mode; get a risk %, a forecast curve and the day it passes 50%. |
| **Study plan** | Say how many concepts you can revise today; get a ranked list, the expected benefit, a "when does it become risky" schedule, and a CSV download. |
| **How it works** | Metrics with confidence ranges, model comparison, ROC, calibration, feature importance, and the data caveat. |

Use your own learner data with **Use my own data** (CSV; only `days_since_learning` is required, template at `/api/template.csv`).

![Study plan](docs/screenshots/3-study-plan.png)

## Results (held-out students, 130 students never seen in training)
| Model | ROC-AUC | Recall | F1 |
|---|---|---|---|
| Gradient Boosting (used) | 0.861 | 0.756 | 0.767 |
| Logistic Regression | 0.858 | 0.748 | 0.757 |
| Random Forest | 0.858 | 0.754 | 0.762 |
| One feature only (time since last revision) | 0.755 | – | – |

* 95% intervals (resampling students): AUC 0.849–0.872, recall 0.725–0.782, F1 0.741–0.787. Recall and F1 meet their 0.75 targets **only narrowly**.
* The difference between the three models is not statistically meaningful (AUC gap +0.0025, 95% CI −0.0002 to +0.0054).
* Practical value: of the 5 concepts flagged per student, 83% were truly forgotten versus 46% for 5 random concepts.

## Please read: limitations
The training data is **simulated** from a forgetting-curve formula, so these numbers show that the pipeline works, not how accurate it would be on real learners. The 60-day forecast and the "if you revise" curve are the model's extrapolations; they were not validated against real future outcomes and are not causal claims. Details in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Project layout
```
app.py                 Flask routes (page + JSON API)
ml.py                  cleaning, features, training, prediction, forecasts, plain-language reasons
train.py               retrain from data/forgetting_dataset.csv
notebooks/Mindra_PML_Project.ipynb   the analysis: data check, EDA, cleaning, split, models, grid search, final test
scripts/build_from_logs.py   convert real interaction logs (ASSISTments / EdNet style) to this schema
tests/                 16 tests: split leakage, curves, API validation, converter
docs/                  model card, interview notes, screenshots
legacy/dashboard.html  the original static dashboard
```

## Using real data
`python scripts/build_from_logs.py logs.csv data/forgetting_dataset.csv`, then `python train.py`. The converter is documented in its header and has only been tested on synthetic logs.
