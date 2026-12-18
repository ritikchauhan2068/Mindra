"""Mindra - forgetting-risk web app.   Run:  python app.py   then open http://127.0.0.1:5000"""
import io
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, Response
from ml import Mindra, NUMERICAL, CATEGORICAL

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024          # 5 MB uploads
mn = Mindra()
H = 60                                                       # look-ahead horizon in days
MAX_UPLOAD_ROWS = 150

TEMPLATE_COLS = ["concept_name", "subject", "difficulty_level", "study_mode", "avg_score", "n_attempts",
                 "hint_count", "n_revisions", "days_since_learning", "days_since_last_revision"]


def r3(a): return np.round(np.asarray(a, float), 3).tolist()


def first_cross(curve, thr):
    """first day on which risk >= thr (None if never within the horizon)"""
    idx = np.where(np.asarray(curve) >= thr)[0]
    return int(idx[0]) if len(idx) else None


def learner_payload(df, source, notes=None):
    d = mn.prepare(df)
    ra, rb = mn.curves(d, H)
    why = mn.reasons(d, ra[:, 0])
    items = []
    for i, r in d.iterrows():
        items.append(dict(
            id=str(df.iloc[i].get("concept_id", f"R{i+1}")) if "concept_id" in df else f"R{i+1}",
            name=str(df.iloc[i]["concept_name"]) if "concept_name" in df and pd.notna(df.iloc[i]["concept_name"]) else f"Concept {i+1}",
            subject=str(r["subject"]) if "subject" in df else "Your concepts",
            type=str(r["concept_type"]), difficulty=str(r["difficulty_level"]), mode=str(r["study_mode"]),
            revisions=int(r["n_revisions"]), avgScore=round(float(r["avg_score"]), 2),
            attempts=int(round(r["n_attempts"])), hints=int(round(r["hint_count"])),
            daysLearned=int(r["days_since_learning"]), daysRevised=int(r["days_since_last_revision"]),
            risk=r3(ra[i]), riskRev=r3(rb[i]), reasons=why[i]))
    return dict(id=source, items=items, horizon=H, notes=notes or [])


def records_for_student(sid):
    sub = mn.heldout[mn.heldout.student_id == sid].sort_values("concept_id")
    return sub.reset_index(drop=True)


@app.get("/")
def index(): return render_template("index.html")


@app.get("/api/meta")
def meta():
    return jsonify(concepts=mn.concepts, students=mn.test_students, info=mn.info, defaults={
        k: (round(v, 2) if isinstance(v, float) else v) for k, v in mn.defaults.items()}, horizon=H)


@app.get("/api/learner/<sid>")
def learner(sid):
    sub = records_for_student(sid)
    if sub.empty: return jsonify(error="Unknown learner"), 404
    return jsonify(learner_payload(sub, sid))


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if not f: return jsonify(error="Please choose a CSV file."), 400
    try:
        df = pd.read_csv(io.BytesIO(f.read()))
    except Exception:
        return jsonify(error="That file could not be read as CSV."), 400
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "days_since_learning" not in df.columns:
        return jsonify(error="The file needs at least a 'days_since_learning' column. Download the template to see the format."), 400
    notes = []
    if "student_id" in df.columns and df["student_id"].nunique() > 1:
        first = df["student_id"].iloc[0]; notes.append(f"File has {df['student_id'].nunique()} learners - showing {first}.")
        df = df[df["student_id"] == first]
    if "concept_id" in df.columns:        # fill concept attributes from the course catalogue where known
        cat = pd.DataFrame(mn.concepts).set_index("concept_id")
        for c in ("concept_name", "subject", "concept_type", "difficulty_level"):
            if c not in df.columns: df[c] = df["concept_id"].map(cat[c])
    if len(df) > MAX_UPLOAD_ROWS:
        notes.append(f"Only the first {MAX_UPLOAD_ROWS} rows were used."); df = df.head(MAX_UPLOAD_ROWS)
    df = df.reset_index(drop=True)
    if "avg_score" in df.columns:
        df["avg_score"] = pd.to_numeric(df["avg_score"], errors="coerce")
        if df["avg_score"].max() > 1: df["avg_score"] = df["avg_score"] / 100
    for c in ("subject", "difficulty_level", "study_mode", "concept_type"):
        if c in df.columns: df[c] = df[c].astype(str).str.strip().str.title().where(df[c].notna())
    bad = [c for c in ("difficulty_level",) if c in df and (~df[c].dropna().isin(["Easy", "Medium", "Hard"])).any()]
    if bad: return jsonify(error="difficulty_level must be Easy, Medium or Hard."), 400
    if "study_mode" in df and (~df["study_mode"].dropna().isin(["Practice", "Video", "Reading"])).any():
        return jsonify(error="study_mode must be Practice, Video or Reading."), 400
    try:
        return jsonify(learner_payload(df, "My data", notes))
    except Exception as e:
        return jsonify(error=f"Could not score this file: {e}"), 400


@app.get("/api/template.csv")
def template():
    rows = [["Recursion", "Algorithms", "Hard", "Video", 0.55, 4, 3, 1, 30, 18],
            ["Loops", "Python Basics", "Easy", "Practice", 0.9, 1, 0, 3, 40, 4],
            ["SQL Joins", "Web & Databases", "Medium", "Reading", 0.62, 3, 2, 0, 21, 21]]
    out = ",".join(TEMPLATE_COLS) + "\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n"
    return Response(out, mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=mindra_template.csv"})


@app.post("/api/check")
def check():
    p = request.get_json(force=True)
    cat = mn.concept_by_id.get(p.get("concept_id"), {})
    try:
        row = dict(
            subject=p.get("subject") or cat.get("subject"), concept_type=p.get("concept_type") or cat.get("concept_type"),
            difficulty_level=p.get("difficulty_level") or cat.get("difficulty_level"), study_mode=p.get("study_mode"),
            avg_score=float(p.get("avg_score", .7)), n_attempts=float(p.get("n_attempts", 2)),
            hint_count=float(p.get("hint_count", 1)), n_revisions=float(p.get("n_revisions", 0)),
            days_since_learning=float(p.get("days_since_learning", 14)),
            days_since_last_revision=float(p.get("days_since_last_revision", 14)))
    except (TypeError, ValueError):
        return jsonify(error="Please enter numbers in the fields."), 400
    for c in ("avg_score",):
        if row[c] > 1: row[c] /= 100
    d = mn.prepare(pd.DataFrame([row]))
    ra, rb = mn.curves(d, H)
    now = float(ra[0, 0]); why = mn.reasons(d, ra[:, :1].ravel())[0]
    return jsonify(
        now=round(now, 3), risk=r3(ra[0]), riskRev=r3(rb[0]), reasons=why,
        revisedNow=round(float(rb[0, 0]), 3),
        day50=first_cross(ra[0], .5), day50Rev=first_cross(rb[0], .5),
        day70=first_cross(ra[0], .7),
        week=round(float(ra[0, 7]), 3), weekRev=round(float(rb[0, 7]), 3),
        month=round(float(ra[0, 30]), 3), monthRev=round(float(rb[0, 30]), 3),
        normalised=dict(days_since_learning=int(d.days_since_learning[0]), days_since_last_revision=int(d.days_since_last_revision[0])))


if __name__ == "__main__":
    app.run(debug=False, port=5000)
