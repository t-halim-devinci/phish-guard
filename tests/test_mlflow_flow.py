"""End-to-end MLflow flow on a tiny dataset: train -> log -> register -> @champion -> load.

Uses a throwaway local MLflow store in a temporary folder: no server, runs in CI.
"""

import json
import sys
from pathlib import Path

import mlflow
import pandas as pd
import pytest
import yaml
from mlflow import MlflowClient

from phishguard.models import register, train

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tiny_project(tmp_path, monkeypatch, sample_df):
    """A temporary project folder with tiny data, params.yaml and a local MLflow store."""
    monkeypatch.chdir(tmp_path)
    Path("data/processed").mkdir(parents=True)
    sample_df.to_csv("data/processed/train.csv", index=False)
    sample_df.to_csv("data/processed/valid.csv", index=False)
    params = {"train": {"model": "logreg", "seed": 42, "alpha": 1.0, "max_iter": 1000}}
    Path("params.yaml").write_text(yaml.safe_dump(params))
    monkeypatch.setattr(train, "RAW_DVC_FILE", REPO_ROOT / train.RAW_DVC_FILE)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield tmp_path
    mlflow.set_tracking_uri(None)


def test_train_logs_a_run_to_mlflow(tiny_project, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train"])
    train.main()
    assert Path("models/latest.joblib").exists()
    runs = mlflow.search_runs(experiment_names=[train.EXPERIMENT])
    assert len(runs) == 1
    assert runs.loc[0, "tags.model_type"] == "logreg"
    assert 0 <= runs.loc[0, "metrics.f1"] <= 1


def test_train_register_and_load_champion(tiny_project, monkeypatch, sample_df):
    monkeypatch.setattr(sys, "argv", ["train"])
    train.main()
    assert Path("models/latest.joblib").exists()
    monkeypatch.setattr(sys, "argv", ["register"])
    register.main()
    version = MlflowClient().get_model_version_by_alias("phishguard", "champion")
    assert str(version.version) == "1"
    model = mlflow.sklearn.load_model("models:/phishguard@champion")
    proba = model.predict_proba(pd.DataFrame({"url": sample_df["url"]}))
    assert proba.shape == (len(sample_df), 2)


def test_register_without_runs_stops_with_a_message(tiny_project):
    with pytest.raises(SystemExit, match="train a model first"):
        register.best_run()


def test_export_creates_the_serving_bundle(tiny_project, monkeypatch):
    """train -> register -> export -> the API loads the bundle with its version."""
    from phishguard.api import main as api
    from phishguard.models import export

    for module, name in [(train, "train"), (register, "register")]:
        monkeypatch.setattr(sys, "argv", [name])
        module.main()
    export.main()

    assert Path("models/pipeline.joblib").exists()
    info = json.loads(Path("models/model_info.json").read_text())
    assert info["version"] == "1"
    model, version = api.load_model()  # relative paths: reads the bundle we just exported
    assert version == "phishguard-v1"
