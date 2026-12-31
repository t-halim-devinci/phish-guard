"""Train the phishing model and save it.

Run with: uv run python -m phishguard.models.train (model from params.yaml)
          uv run python -m phishguard.models.train --model random_forest
Outputs: models/latest.joblib and reports/train_metrics.json
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from phishguard.features.url_features import make_feature_transformer

DATA_DIR = Path("data/processed")
MODEL_PATH = Path("models/latest.joblib")
METRICS_PATH = Path("reports/train_metrics.json")


def load_params(path: str = "params.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["train"]


def make_model(name: str, params: dict):
    """Return the classifier for a model name. Simple models on purpose."""
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")  # baseline: always the majority class
    if name == "logreg":
        return LogisticRegression(alpha=params["alpha"], max_iter=params["max_iter"])
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            random_state=params["seed"],
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(name: str, params: dict) -> Pipeline:
    """Raw URL in, prediction out: the same object is used by the API."""
    return Pipeline(
        [
            ("features", make_feature_transformer()),
            ("scaler", StandardScaler()),
            ("model", make_model(name, params)),
        ]
    )


def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """Metrics for the phishing class (1)."""
    assert list(pipeline.classes_) == [0, 1]  # so column 1 of predict_proba = phishing
    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "roc_auc": round(roc_auc_score(y, proba), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="override train.model from params.yaml")
    args = parser.parse_args()
    params = load_params()
    name = args.model or params["model"]

    train = pd.read_csv(DATA_DIR / "train.csv")
    valid = pd.read_csv(DATA_DIR / "valid.csv")

    pipeline = build_pipeline(name, params)
    pipeline.fit(train[["url"]], train["is_phishing"])
    metrics = evaluate(pipeline, valid[["url"]], valid["is_phishing"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({"model": name, **metrics}, indent=2))
    print(f"{name}: {metrics}")


if __name__ == "__main__":
    main()
