"""Convert raw interaction logs (ASSISTments / EdNet / any tutoring platform) into Mindra's training schema.

Input CSV (one row per interaction), column names configurable on the command line:
    user_id, skill_id, timestamp (ISO text or epoch seconds), correct (0/1)
    optional: hints, response_time_sec, study_mode, skill_name, subject, difficulty_level, concept_type

Mapping (one reasonable choice - check it against your platform):
  * For each (user, skill) the LAST interaction that happens at least --min-gap days after the previous one is the
    delayed retention check.  forgotten = 1 if the score on that check day is < 0.5.
  * Everything before the check is the learning history:
        n_attempts, first/last/avg score, hint_count, avg_response_time_sec
        n_revisions              = distinct practice days after the first day
        days_since_learning      = check time  - first interaction
        days_since_last_revision = check time  - last learning interaction
Run:  python scripts/build_from_logs.py logs.csv data/forgetting_dataset.csv   then   python train.py
NOTE: written to be easy to audit; it has only been tested on synthetic logs, not on the real datasets.
"""
import argparse
import numpy as np
import pandas as pd

DAY = 86400.0


def to_seconds(ts):
    num = pd.to_numeric(ts, errors="coerce")
    if num.notna().mean() > 0.9:
        return num.astype(float) / (1000.0 if num.median() > 1e11 else 1.0)    # epoch seconds or milliseconds
    return pd.to_datetime(ts, errors="coerce", utc=True).astype("int64") / 1e9


def build(logs, user="user_id", skill="skill_id", ts="timestamp", correct="correct", min_gap=7.0):
    d = logs.copy()
    d["_t"] = to_seconds(d[ts]); d = d.dropna(subset=["_t"]).sort_values([user, skill, "_t"])
    d["_day"] = np.floor(d["_t"] / DAY)
    rows = []
    for (u, s), g in d.groupby([user, skill], sort=False):
        days = g["_day"].unique()
        if len(days) < 2: continue
        # the check day is the last practice day that follows a gap of at least min_gap days
        gaps = np.diff(days)
        cand = np.where(gaps >= min_gap)[0]
        if len(cand) == 0: continue
        check_day = days[cand[-1] + 1]
        learn, check = g[g["_day"] < check_day], g[g["_day"] == check_day]
        if learn.empty: continue
        t_check = check["_t"].min()
        score = learn[correct].astype(float)
        rt = learn["response_time_sec"] if "response_time_sec" in learn else pd.Series(dtype=float)
        rows.append(dict(
            student_id=u, concept_id=s,
            n_attempts=len(learn), first_score=float(score.iloc[0]), last_score=float(score.iloc[-1]), avg_score=float(score.mean()),
            hint_count=float(learn["hints"].sum()) if "hints" in learn else np.nan,
            avg_response_time_sec=float(rt.mean()) if len(rt) else np.nan,
            n_revisions=int(learn["_day"].nunique() - 1),
            days_since_learning=int(round((t_check - learn["_t"].min()) / DAY)),
            days_since_last_revision=int(round((t_check - learn["_t"].max()) / DAY)),
            forgotten=int(check[correct].astype(float).mean() < 0.5),
            study_mode=learn["study_mode"].mode().iloc[0] if "study_mode" in learn else "Practice"))
    out = pd.DataFrame(rows)
    # attach optional catalogue columns
    for col, default in [("skill_name", None), ("subject", "General"), ("difficulty_level", None), ("concept_type", "Applied")]:
        if col in d.columns: out[col] = out["concept_id"].map(d.groupby(skill)[col].first())
    out["concept_name"] = out["skill_name"] if "skill_name" in out else out["concept_id"].astype(str)
    out["subject"] = out["subject"] if "subject" in out else "General"
    out["concept_type"] = out["concept_type"] if "concept_type" in out else "Applied"
    if "difficulty_level" not in out:   # derive difficulty from the cohort's average first-attempt score on the skill
        m = out.groupby("concept_id")["first_score"].transform("mean")
        out["difficulty_level"] = pd.cut(m, [-1, m.quantile(.33), m.quantile(.66), 2], labels=["Hard", "Medium", "Easy"]).astype(str)
    cols = ["student_id", "concept_id", "subject", "concept_name", "concept_type", "difficulty_level", "study_mode", "n_attempts", "first_score",
            "last_score", "avg_score", "hint_count", "avg_response_time_sec", "n_revisions", "days_since_learning", "days_since_last_revision", "forgotten"]
    return out[cols]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs"); ap.add_argument("out")
    for a, dflt in [("user", "user_id"), ("skill", "skill_id"), ("ts", "timestamp"), ("correct", "correct")]:
        ap.add_argument(f"--{a}", default=dflt, help=f"name of the {a} column")
    ap.add_argument("--min-gap", type=float, default=7.0, help="minimum days between learning and the retention check")
    a = ap.parse_args()
    res = build(pd.read_csv(a.logs), a.user, a.skill, a.ts, a.correct, a.min_gap)
    res.to_csv(a.out, index=False)
    print(f"wrote {len(res):,} records ({res['student_id'].nunique()} students) -> {a.out};  forgotten rate {res['forgotten'].mean():.1%}")
