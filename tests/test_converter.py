import numpy as np, pandas as pd
from scripts.build_from_logs import build


def synthetic_logs():
    rng = np.random.default_rng(0); rows = []
    for u in range(30):
        for s in range(4):
            t0 = 1_700_000_000
            for k, off in enumerate([0, 0.01, 2, 5]):                       # learning sessions
                rows.append((f"u{u}", f"k{s}", t0 + off * 86400 + k, int(rng.random() < .7), int(rng.integers(0, 3)), 30 + rng.random() * 10))
            rows.append((f"u{u}", f"k{s}", t0 + 25 * 86400, int(rng.random() < .4), 0, 40.0))   # delayed check, 20 days later
    return pd.DataFrame(rows, columns=["user_id", "skill_id", "timestamp", "correct", "hints", "response_time_sec"])


def test_converter_matches_schema():
    out = build(synthetic_logs())
    assert len(out) == 120 and out["forgotten"].isin([0, 1]).all()
    assert (out["days_since_learning"] >= out["days_since_last_revision"]).all()
    assert out["days_since_last_revision"].min() >= 15                       # check is ~20 days after the last session
    assert out["n_revisions"].between(0, 5).all()
    expected = pd.read_csv("data/forgetting_dataset.csv", nrows=1).columns
    assert list(out.columns) == list(expected)
