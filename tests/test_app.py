import io
import pytest
import app as appmod


@pytest.fixture(scope="module")
def c():
    return appmod.app.test_client()


def test_home_and_meta(c):
    assert c.get("/").status_code == 200
    m = c.get("/api/meta").json
    assert len(m["concepts"]) == 30 and len(m["students"]) > 100


def test_learner_payload(c):
    sid = c.get("/api/meta").json["students"][0]
    j = c.get(f"/api/learner/{sid}").json
    assert len(j["items"]) == 30 and len(j["items"][0]["risk"]) == 61
    assert c.get("/api/learner/NOPE").status_code == 404


def test_check_ok_and_bad_input(c):
    r = c.post("/api/check", json=dict(concept_id="C13", study_mode="Video", avg_score=.6, n_revisions=0, days_since_learning=20, days_since_last_revision=20))
    assert r.status_code == 200 and 0 <= r.json["now"] <= 1 and len(r.json["risk"]) == 61
    assert r.json["revisedNow"] <= r.json["now"]
    assert c.post("/api/check", json=dict(avg_score="abc")).status_code == 400


def _up(c, text):
    return c.post("/api/upload", data={"file": (io.BytesIO(text.encode()), "x.csv")}, content_type="multipart/form-data")


def test_upload_valid_and_percent_scores(c):
    r = _up(c, "concept_name,avg_score,days_since_learning,n_revisions,days_since_last_revision\nA,80,10,1,4\nB,40,30,0,30\n")
    assert r.status_code == 200 and len(r.json["items"]) == 2
    assert r.json["items"][0]["avgScore"] == pytest.approx(.8)       # 0-100 scores are rescaled


def test_upload_rejects_bad_files(c):
    assert _up(c, "a,b\n1,2\n").status_code == 400                                               # missing required column
    assert _up(c, "days_since_learning,difficulty_level\n5,Impossible\n").status_code == 400     # invalid category
    assert c.post("/api/upload").status_code == 400                                              # no file


def test_template_downloads_and_scores(c):
    t = c.get("/api/template.csv")
    assert t.status_code == 200 and _up(c, t.data.decode()).status_code == 200
