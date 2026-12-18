import numpy as np, pandas as pd, pytest
import ml


@pytest.fixture(scope="module")
def mn():
    return ml.Mindra()


def row(**kw):
    base = dict(subject="Algorithms", concept_type="Conceptual", difficulty_level="Medium", study_mode="Video", avg_score=.65, n_attempts=2,
                hint_count=1, n_revisions=0, days_since_learning=20, days_since_last_revision=20)
    base.update(kw); return pd.DataFrame([base])


def test_engineered_features_exist():
    d = ml.add_features(ml.Mindra().prepare(row(first_score=.5, last_score=.7)))
    for c in ml.ENGINEERED: assert c in d.columns
    assert d["never_revised"].iloc[0] == 1


def test_prepare_fills_missing_and_clips(mn):
    d = mn.prepare(pd.DataFrame([dict(days_since_learning=10, avg_score=150, n_revisions=2, days_since_last_revision=99)]))
    assert d["avg_score"].iloc[0] == 1.0                      # clipped to a probability
    assert d["days_since_last_revision"].iloc[0] <= d["days_since_learning"].iloc[0]
    assert not d[ml.NUMERICAL + ml.CATEGORICAL].isna().any().any()


def test_never_revised_means_last_revision_equals_learning(mn):
    d = mn.prepare(row(n_revisions=0, days_since_learning=30, days_since_last_revision=3))
    assert d["days_since_last_revision"].iloc[0] == 30


def test_curves_are_valid_probabilities_and_monotone(mn):
    ra, rb = mn.curves(mn.prepare(row(n_revisions=1, days_since_last_revision=8)), 60)
    assert ra.shape == (1, 61)
    assert ((ra >= 0) & (ra <= 1)).all() and ((rb >= 0) & (rb <= 1)).all()
    assert (np.diff(ra[0]) >= -1e-12).all() and (np.diff(rb[0]) >= -1e-12).all()   # forgetting never reverses
    assert (rb[0] <= ra[0] + 1e-12).all()                                           # revising never looks worse


def test_more_revisions_and_recency_lower_risk(mn):
    never = mn.predict_rows(mn.prepare(row(n_revisions=0, days_since_learning=30)))[0]
    often = mn.predict_rows(mn.prepare(row(n_revisions=5, days_since_learning=30, days_since_last_revision=3)))[0]
    assert often < never


def test_higher_score_lowers_risk(mn):
    lo = mn.predict_rows(mn.prepare(row(avg_score=.3)))[0]; hi = mn.predict_rows(mn.prepare(row(avg_score=.9)))[0]
    assert hi < lo


def test_student_split_has_no_overlap():
    raw = pd.read_csv(ml.DATA)
    clean, caps, tr, te = ml.clean_data(raw)
    assert set(clean.iloc[tr]["student_id"]).isdisjoint(set(clean.iloc[te]["student_id"]))
    assert abs(len(te) / len(clean) - .2) < .03


def test_caps_come_from_training_students_only():
    raw = pd.read_csv(ml.DATA)
    clean, caps, tr, te = ml.clean_data(raw)
    d = raw.drop_duplicates().reset_index(drop=True)
    expected = ml.iqr_bounds(d.iloc[tr]["avg_response_time_sec"].dropna(), 3)[1]
    assert caps["avg_response_time_sec"][1] == pytest.approx(expected)


def test_published_metrics_meet_declared_targets(mn):
    gb = mn.info["results"]["Gradient Boosting"]
    assert gb["auc"] >= .80 and gb["recall"] >= .75 and gb["f1"] >= .75
