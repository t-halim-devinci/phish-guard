import json

import joblib

from phishguard.api import main
from phishguard.models.train import build_pipeline

PARAMS = {"alpha": 1.0, "max_iter": 1000}


def test_dummy_model_when_no_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "missing.joblib")
    model, version = main.load_model()
    assert version == "dummy"


def test_exported_bundle_is_loaded(sample_df, tmp_path, monkeypatch):
    """A bundle like the one written by phishguard.models.export is served with its version."""
    pipeline = build_pipeline("logreg", PARAMS).fit(sample_df[["url"]], sample_df["is_phishing"])
    joblib.dump(pipeline, tmp_path / "pipeline.joblib")
    (tmp_path / "model_info.json").write_text(json.dumps({"name": "phishguard", "version": "3"}))
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "pipeline.joblib")
    monkeypatch.setattr(main, "MODEL_INFO_PATH", tmp_path / "model_info.json")

    model, version = main.load_model()

    assert version == "phishguard-v3"
    assert model.predict_proba(sample_df[["url"]]).shape == (len(sample_df), 2)
