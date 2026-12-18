# Interview notes – Mindra

## 30-second pitch
"Mindra predicts which programming concepts a learner is about to forget, so revision time can be targeted. I built the whole pipeline on a simulated dataset: cleaning, feature engineering, three tuned models compared under a student-level split, honest evaluation with confidence intervals, and a Flask app with a heat map, a single-concept checker and a study planner. The model ranks forgotten concepts well (AUC 0.86), and the 5 concepts it flags per student are forgotten 83% of the time versus 46% at random."

## Questions you should expect
**Why simulated data? Doesn't that make the results meaningless?**
Real logs with delayed re-tests were not available to me. So the results show the pipeline and design work, not real accuracy. I say so in the app, README and model card, and I wrote `build_from_logs.py` so the same code can run on real logs.

**Why split by student?**
Each student has 30 rows. A random row split would put the same student in train and test, and the model could memorise student habits. Splitting by student tests generalisation to new learners.

**How did you avoid leakage?**
I split students first. Outlier fences, feature selection and imputation use training data only, and I picked the final model by cross-validation, not by test score. In review I found my first version had computed fences and feature selection on all rows and chosen the model on the test set. I fixed both; the headline numbers did not change, which I report as a check, not a victory.

**Why Gradient Boosting if Logistic Regression is about as good?**
It was marginally best on cross-validation. A bootstrap on test students shows the AUC gap (+0.0025, CI −0.0002 to +0.0054) is not meaningful, so Logistic Regression would be a defensible production choice for explainability.

**What does the model add over a simple rule?**
The one-feature rule (days since last revision) gets AUC 0.755; the model gets 0.861. Most of the remaining gain comes from the initial score and revision count, not model complexity. On simulated data that is expected.

**Can you trust "70% risk"?**
Calibration plot gap is 2.4 points on held-out students, but that is on simulated data.

**Is "if you revise today" causal?**
No. It is what the model associates with an extra revision. The model has seen snapshots, not people before and after revising. A randomised study would be needed.

**Why recall and F1 as targets?**
Missing a fading concept costs more than an unnecessary reminder. I also analysed the threshold: 0.42 gives recall 0.82 at precision 0.74.

**What would you do next?**
Real data with delayed re-tests; survival analysis for time to forgetting; per-student decay rates; a spaced-repetition scheduler tested in an A/B test; SHAP explanations.

## Numbers to remember
AUC 0.861 (0.849–0.872) · recall 0.756 · F1 0.767 · top-5 precision 83% vs 46% · calibration gap 0.024 · 19,500 records, 650 students, 30 concepts · test = 130 unseen students.
