import json

import joblib

from phishguard.models import evaluate
from phishguard.models.train import build_pipeline


def test_evaluate_writes_test_metrics(sample_df, tmp_path, monkeypatch):
    pipeline = build_pipeline("logreg", {"alpha": 1.0, "max_iter": 1000})
    pipeline.fit(sample_df[["url"]], sample_df["is_phishing"])

    joblib.dump(pipeline, tmp_path / "latest.joblib")
    sample_df.to_csv(tmp_path / "test.csv", index=False)

    monkeypatch.setattr(
        evaluate,
        "MODEL_PATH",
        tmp_path / "latest.joblib",
    )
    monkeypatch.setattr(
        evaluate,
        "TEST_PATH",
        tmp_path / "test.csv",
    )
    monkeypatch.setattr(
        evaluate,
        "METRICS_PATH",
        tmp_path / "test_metrics.json",
    )

    evaluate.main()

    metrics = json.loads((tmp_path / "test_metrics.json").read_text())
    assert {"accuracy", "f1", "roc_auc"} <= set(metrics)
