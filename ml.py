"""Mindra ML core: reproduces the notebook pipeline (Steps 5-12) and serves predictions."""
import json, os, tempfile, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve, brier_score_loss)

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "forgetting_dataset.csv")
MODEL_DIR = os.path.join(HERE, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "mindra_model.joblib")
HELDOUT_PATH = os.path.join(MODEL_DIR, "heldout_records.csv")
TMP_MODEL_DIR = os.path.join(tempfile.gettempdir(), "mindra_model")
N_JOBS = 1 if os.environ.get("VERCEL") else 2
SEED = 42

TARGET = "forgotten"
CATEGORICAL = ["subject", "concept_type", "difficulty_level", "study_mode"]
NUMERICAL = ["n_attempts", "first_score", "last_score", "avg_score", "hint_count",
             "avg_response_time_sec", "n_revisions", "days_since_learning", "days_since_last_revision"]
ENGINEERED = ["revision_rate_per_week", "recency_ratio", "score_gain", "attempts_per_revision",
              "hint_rate", "log_days_since_last_rev", "never_revised"]
# final selection from notebook Step 6 (redundant / uninformative columns dropped)
SELECTED_NUM = ["n_attempts", "avg_score", "hint_count", "avg_response_time_sec", "n_revisions",
                "days_since_learning", "revision_rate_per_week", "recency_ratio", "attempts_per_revision",
                "hint_rate", "log_days_since_last_rev", "never_revised"]
FEATURES = SELECTED_NUM + CATEGORICAL
# tuned hyper-parameters from notebook Step 11
GB_PARAMS = dict(min_samples_leaf=100, max_leaf_nodes=7, max_iter=300, learning_rate=0.05, l2_regularization=10)
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=40, max_features=0.5, max_depth=None)

HOW_PLAIN = {  # plain-language names used by the UI
    "avg_score": "Average score", "log_days_since_last_rev": "Time since last revision",
    "days_since_learning": "Time since first learned", "revision_rate_per_week": "Revision frequency",
    "study_mode": "Study mode", "difficulty_level": "Difficulty", "hint_count": "Hints used",
    "n_revisions": "Number of revisions", "n_attempts": "Attempts", "recency_ratio": "Revision recency ratio",
    "attempts_per_revision": "Attempts per revision", "hint_rate": "Hints per attempt",
    "avg_response_time_sec": "Response time", "never_revised": "Never revised",
    "subject": "Subject", "concept_type": "Concept type",
}


def add_features(d):
    d = d.copy()
    d["revision_rate_per_week"] = d["n_revisions"] / (d["days_since_learning"].clip(lower=1) / 7)
    d["recency_ratio"] = d["days_since_last_revision"] / d["days_since_learning"].clip(lower=1)
    d["score_gain"] = d["last_score"] - d["first_score"]
    d["attempts_per_revision"] = d["n_attempts"] / (1 + d["n_revisions"])
    d["hint_rate"] = d["hint_count"] / d["n_attempts"].clip(lower=1)
    d["log_days_since_last_rev"] = np.log1p(d["days_since_last_revision"])
    d["never_revised"] = (d["n_revisions"] == 0).astype(int)
    return d


def make_preprocessor(scale):
    num = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num), SELECTED_NUM),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL)])


def iqr_bounds(s, k):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return q1 - k * i, q3 + k * i


def clean_data(df):
    """Notebook Step 5: de-duplicate, split STUDENTS into train/test, then cap outliers using fences from training students only.
    Returns (clean_df, caps, train_idx, test_idx)."""
    c = df.drop_duplicates().reset_index(drop=True)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(c, c[TARGET], c["student_id"]))
    train = c.iloc[tr]
    caps = {}
    lo, hi = iqr_bounds(train["avg_response_time_sec"].dropna(), 3)
    caps["avg_response_time_sec"] = (max(lo, 0.0), hi)
    for col in ["hint_count", "n_attempts"]:
        caps[col] = (0.0, iqr_bounds(train[col].dropna(), 3)[1])
    for col, (lo, hi) in caps.items():
        c[col] = c[col].clip(lower=lo, upper=hi)
    return c, caps, tr, te


def metrics_for(model, X, y):
    p = model.predict_proba(X)[:, 1]; pred = (p >= .5).astype(int)
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred), recall=recall_score(y, pred),
                f1=f1_score(y, pred), auc=roc_auc_score(y, p), brier=brier_score_loss(y, p))


def train(verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    raw = pd.read_csv(DATA)
    clean, caps, tr, te = clean_data(raw)
    fe = add_features(clean)
    X, y = fe[FEATURES], fe[TARGET]
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    log(f"train {len(tr):,} rows / test {len(te):,} rows (different students)")

    models = {
        "Logistic Regression": Pipeline([("prep", make_preprocessor(True)),
                                         ("clf", LogisticRegression(C=10, max_iter=2000, random_state=SEED))]),
        "Random Forest": Pipeline([("prep", make_preprocessor(False)),
                                   ("clf", RandomForestClassifier(n_jobs=N_JOBS, random_state=SEED, **RF_PARAMS))]),
        "Gradient Boosting": Pipeline([("prep", make_preprocessor(False)),
                                       ("clf", HistGradientBoostingClassifier(random_state=SEED, **GB_PARAMS))]),
    }
    results, roc = {}, {}
    for n, m in models.items():
        m.fit(Xtr, ytr); results[n] = metrics_for(m, Xte, yte)
        f, t, _ = roc_curve(yte, m.predict_proba(Xte)[:, 1])
        idx = np.unique(np.linspace(0, len(f) - 1, 60).astype(int))
        roc[n] = dict(fpr=f[idx].round(4).tolist(), tpr=t[idx].round(4).tolist(), auc=round(results[n]["auc"], 4))
        log(f"  {n:<20s} AUC {results[n]['auc']:.4f}  F1 {results[n]['f1']:.4f}")
    final = models["Gradient Boosting"]
    p = final.predict_proba(Xte)[:, 1]
    cm = confusion_matrix(yte, (p >= .5).astype(int))
    perm = permutation_importance(final, Xte, yte, scoring="roc_auc", n_repeats=8, random_state=SEED, n_jobs=N_JOBS)
    imp = sorted(zip(Xte.columns, perm.importances_mean), key=lambda t: -t[1])[:10]
    frac, mean_p = calibration_curve(yte, p, n_bins=10, strategy="quantile")

    # does ranking by risk help? (notebook Step 12) top-k per held-out student vs random k
    te_df = fe.iloc[te].assign(p=p); rng = np.random.default_rng(SEED); topk = []
    for k in (3, 5, 8):
        pm, pr, cm_, cr = [], [], [], []
        for _, g in te_df.groupby("student_id"):
            tot = max(g[TARGET].sum(), 1)
            top = g.nlargest(k, "p")[TARGET].sum(); rd = g.sample(k, random_state=int(rng.integers(10**9)))[TARGET].sum()
            pm.append(top / k); pr.append(rd / k); cm_.append(top / tot); cr.append(rd / tot)
        topk.append(dict(k=k, prec_model=float(np.mean(pm)), prec_random=float(np.mean(pr)),
                         caught_model=float(np.mean(cm_)), caught_random=float(np.mean(cr))))

    # student-level bootstrap (resample students, not rows) for honest uncertainty + a one-feature baseline
    te_students = fe.iloc[te]["student_id"].values; yt = yte.values
    by_s = [np.where(te_students == s_)[0] for s_ in np.unique(te_students)]
    rngb = np.random.default_rng(SEED); bs = {"auc": [], "recall": [], "f1": []}
    for _ in range(300):
        ids = np.concatenate([by_s[i] for i in rngb.integers(0, len(by_s), len(by_s))])
        bs["auc"].append(roc_auc_score(yt[ids], p[ids])); bs["recall"].append(recall_score(yt[ids], p[ids] >= .5)); bs["f1"].append(f1_score(yt[ids], p[ids] >= .5))
    ci = {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in bs.items()}
    one_feat_auc = float(roc_auc_score(yte, fe.iloc[te]["days_since_last_revision"]))

    concepts = (raw[["concept_id", "concept_name", "subject", "concept_type", "difficulty_level"]]
                .drop_duplicates("concept_id").sort_values("concept_id").to_dict("records"))
    train_rows = clean.iloc[tr]                      # defaults come from training students only
    defaults = {c: float(train_rows[c].median()) for c in NUMERICAL}
    defaults.update({c: train_rows[c].mode().iloc[0] for c in CATEGORICAL})
    test_students = sorted(fe.iloc[te]["student_id"].unique().tolist())

    info = dict(
        dataset=dict(rows=int(len(clean)), students=int(clean.student_id.nunique()), concepts=len(concepts),
                     forgotten_rate=float(clean[TARGET].mean()), test_rows=int(len(te)), test_students=len(test_students),
                     train_students=int(fe.iloc[tr]["student_id"].nunique())),
        results={k: {m: round(float(v), 4) for m, v in r.items()} for k, r in results.items()},
        roc=roc, confusion=cm.tolist(),
        importance=[dict(feature=f, label=HOW_PLAIN.get(f, f), value=round(float(v), 4)) for f, v in imp],
        calibration=dict(predicted=mean_p.round(3).tolist(), observed=frac.round(3).tolist(),
                         gap=round(float(np.mean(np.abs(frac - mean_p))), 3)),
        topk=topk, targets=dict(auc=.80, recall=.75, f1=.75), ci=ci, one_feature_auc=round(one_feat_auc, 3))
    import sklearn
    bundle = dict(sklearn_version=sklearn.__version__, model=final, caps=caps, defaults=defaults, concepts=concepts, test_students=test_students, info=info)
    heldout_df = fe.iloc[te].drop(columns=["score_gain"])
    try:
        _save_artifacts(MODEL_DIR, bundle, heldout_df)
    except OSError:
        _save_artifacts(TMP_MODEL_DIR, bundle, heldout_df)
    log("saved model bundle")
    return bundle


def _save_artifacts(out_dir, bundle, heldout_df):
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(bundle, os.path.join(out_dir, "mindra_model.joblib"))
    heldout_df.to_csv(os.path.join(out_dir, "heldout_records.csv"), index=False)


def _load_bundle(path, heldout_path):
    if not (os.path.exists(path) and os.path.exists(heldout_path)):
        return None
    try:
        b = joblib.load(path)
        import sklearn
        if b.get("sklearn_version") != sklearn.__version__:
            print("scikit-learn version differs from the saved model - retraining for this environment...")
            return None
        return b
    except Exception:
        return None


class Mindra:
    def __init__(self):
        heldout_path = HELDOUT_PATH
        b = _load_bundle(MODEL_PATH, HELDOUT_PATH)
        if b is None:
            tmp_model = os.path.join(TMP_MODEL_DIR, "mindra_model.joblib")
            tmp_heldout = os.path.join(TMP_MODEL_DIR, "heldout_records.csv")
            b = _load_bundle(tmp_model, tmp_heldout)
            if b is not None:
                heldout_path = tmp_heldout
        if b is None:
            print("Training the model (about 10-20 seconds)...")
            b = train()
            if _load_bundle(MODEL_PATH, HELDOUT_PATH) is None:
                heldout_path = os.path.join(TMP_MODEL_DIR, "heldout_records.csv")
        self.model, self.caps, self.defaults = b["model"], b["caps"], b["defaults"]
        self.concepts, self.test_students, self.info = b["concepts"], b["test_students"], b["info"]
        self.concept_by_id = {c["concept_id"]: c for c in self.concepts}
        self.heldout = pd.read_csv(heldout_path)

    # ---------- helpers ----------
    def prepare(self, df):
        """Fill missing columns with training defaults, apply the training caps, enforce basic sanity."""
        d = df.copy()
        for c in NUMERICAL:
            if c not in d: d[c] = np.nan
            d[c] = pd.to_numeric(d[c], errors="coerce")
        for c in CATEGORICAL:
            if c not in d: d[c] = self.defaults[c]
            d[c] = d[c].fillna(self.defaults[c])
        # a single score is enough: derive the others if only one was supplied
        sc = d[["first_score", "last_score", "avg_score"]]
        d["avg_score"] = d["avg_score"].fillna(sc.mean(axis=1)).fillna(self.defaults["avg_score"])
        d["last_score"] = d["last_score"].fillna(d["avg_score"]); d["first_score"] = d["first_score"].fillna(d["avg_score"])
        for c in NUMERICAL:
            d[c] = d[c].fillna(self.defaults[c])
        for c, (lo, hi) in self.caps.items():
            d[c] = d[c].clip(lower=lo, upper=hi)
        d["avg_score"] = d["avg_score"].clip(0, 1)
        for c in ("days_since_learning", "days_since_last_revision", "n_revisions"):
            d[c] = d[c].clip(lower=0)
        d["days_since_last_revision"] = np.minimum(d["days_since_last_revision"], d["days_since_learning"])
        d.loc[d["n_revisions"] == 0, "days_since_last_revision"] = d["days_since_learning"]
        return d.reset_index(drop=True)

    def predict_rows(self, d):
        return self.model.predict_proba(add_features(d)[FEATURES])[:, 1]

    def curves(self, d, horizon=60):
        """For each row: risk on days 0..horizon if nothing is done, and if the concept is revised today."""
        n, H = len(d), horizon + 1
        days = np.tile(np.arange(H), n)
        base = d.loc[d.index.repeat(H)].reset_index(drop=True)
        a = base.copy()
        a["days_since_learning"] += days; a["days_since_last_revision"] += days
        b = base.copy()
        b["days_since_learning"] += days; b["n_revisions"] += 1; b["days_since_last_revision"] = days
        ra = self.predict_rows(a).reshape(n, H); rb = self.predict_rows(b).reshape(n, H)
        ra = np.maximum.accumulate(ra, axis=1)       # forgetting never reverses with time
        rb = np.minimum(rb, ra)                      # revising can't make things worse
        rb = np.maximum.accumulate(rb, axis=1)
        return ra, rb

    def reasons(self, d, now):
        """Local explanations: how much does risk fall if one weak spot were fixed? (plain-language, top 2)"""
        fixes = {
            "recency": lambda x: x.assign(days_since_last_revision=np.minimum(x["days_since_last_revision"], 2)),
            "revs": lambda x: x.assign(n_revisions=np.maximum(x["n_revisions"], 3),
                                       days_since_last_revision=np.where(x["n_revisions"] == 0, 5, x["days_since_last_revision"])),
            "score": lambda x: x.assign(avg_score=np.maximum(x["avg_score"], .8)),
            "hints": lambda x: x.assign(hint_count=0),
            "diff": lambda x: x.assign(difficulty_level="Easy"),
            "mode": lambda x: x.assign(study_mode="Practice"),
        }
        drops = {k: now - self.predict_rows(f(d)) for k, f in fixes.items()}
        out = []
        for i in range(len(d)):
            r = d.iloc[i]; cand = []
            def add(k, text):
                if drops[k][i] > .02: cand.append((drops[k][i], text))
            dl, lr = int(r.days_since_last_revision), int(r.n_revisions)
            if r.n_revisions == 0: add("revs", "Never revised")
            elif lr >= 0: add("recency", f"Last revised {int(r.days_since_last_revision)} days ago")
            add("score", f"Average score {r.avg_score:.0%}")
            add("hints", f"Needed {int(r.hint_count)} hints")
            add("diff", "Hard concept" if r.difficulty_level == "Hard" else f"{r.difficulty_level}-difficulty concept")
            if r.study_mode != "Practice": add("mode", f"Studied by {r.study_mode.lower()}")
            cand.sort(key=lambda t: -t[0]); out.append([t for _, t in cand[:2]])
        return out
