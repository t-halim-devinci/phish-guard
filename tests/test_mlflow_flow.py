"""End-to-end MLflow flow on a tiny dataset: train -> log a run (register comes next).

Uses a throwaway local MLflow store in a temporary folder: no server, runs in CI.
"""

import sys
from pathlib import Path

import mlflow
import pytest
import yaml

from phishguard.models import train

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
