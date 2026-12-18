# Model card – Mindra forgetting-risk model

**Task.** For one learner and one concept, estimate the probability that the concept is forgotten (`forgotten = 1`) at its next retention check.
**Model.** Gradient Boosting (scikit-learn `HistGradientBoostingClassifier`; `max_leaf_nodes=7, min_samples_leaf=100, learning_rate=0.05, max_iter=300, l2=10`), chosen on cross-validation AUC over training students.
**Inputs (12 numeric + 4 categorical).** attempts, average score, hints, response time, revisions, days since learning, revision rate, recency ratio, attempts per revision, hint rate, log days since last revision, never-revised flag; subject, concept type, difficulty, study mode.

## Data
19,500 simulated records (650 students × 30 concepts) after removing 195 duplicates. Labels come from a latent memory-stability formula with noise; 46.8% are "forgotten". Missing values (2–5% in four columns) and response-time outliers were injected on purpose and handled in cleaning.

## Evaluation protocol
* Split by **student** (80/20), made before any data-dependent step. Outlier fences, feature selection and imputation statistics use training students only.
* Model chosen by 5-fold grouped cross-validation, never on the test set. The test set is used once for reporting.
* Uncertainty: student-level bootstrap (resampling students, not rows).

## Results
ROC-AUC 0.861 (95% CI 0.849–0.872), recall 0.756 (0.725–0.782), F1 0.767 (0.741–0.787), Brier 0.153, mean calibration gap 0.024.
Threshold 0.5. Lowering it to 0.42 (picked on out-of-fold training predictions) raises recall to 0.819 at precision 0.739.

## Intended use
Teaching and portfolio demonstration of a leakage-safe ML workflow; prototyping a revision planner.

## Not intended for
Decisions about real students. Nothing here has been validated on real learner data.

## Known limitations
1. **Simulated data.** The relationship between features and labels was written by the author, so performance is optimistic and the ranking of features reflects the simulator.
2. **Weak model advantage.** A single feature already reaches AUC 0.755; Logistic Regression is statistically as good as the final model.
3. **Forecasts are extrapolations.** The model sees snapshots. "Look ahead" advances the two time columns and re-predicts; "if you revise" adds one revision and resets recency. Neither was validated on observed future outcomes, and neither is a causal estimate.
4. **Narrow margins.** Recall and F1 clear 0.75 by about 0.006 and 0.017; the intervals include 0.75 for recall.
5. **Fairness and privacy.** Real use would involve personal learning data; risk scores should support, not label, learners.

## Changes from v1 (found in review)
Test students influenced outlier fences and feature selection; the weak-feature cut-off was below the noise floor; the final model was picked on test AUC; no baselines or confidence intervals; the heat map's time axis meant "as if learned N days ago". All fixed in the v2 notebook (see its first cells).
