"""Train the phishing model, save it and track the run in MLflow.

Run with (MLflow server started first):
    uv run --env-file .env python -m phishguard.models.train (params.yaml)
    uv run --env-file .env python -m phishguard.models.train --model random_forest
Outputs: models/latest.joblib, reports/train_metrics.json and one MLflow run
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save figures without opening a window

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from phishguard.features.url_features import make_feature_transformer  # noqa: E402

DATA_DIR = Path("data/processed")
RAW_DVC_FILE = Path("data/raw/PhiUSIIL_Phishing_URL_Dataset.csv.dvc")
MODEL_PATH = Path("models/latest.joblib")
METRICS_PATH = Path("reports/train_metrics.json")
EXPERIMENT = "phishguard"
# MLflow saves the model with skops, which only loads types we explicitly trust:
# our own feature function (from this repo) and the tree structure used by random forests.
TRUSTED_TYPES = [
    "phishguard.features.url_features.extract_features_df",
    "sklearn.tree._tree.Tree",
]
# Which params.yaml values matter for each model (only these are logged)
MODEL_PARAMS = {
    "dummy": [],
    "logreg": ["alpha", "max_iter"],
    "random_forest": ["n_estimators", "max_depth", "seed"],
}


def load_params(path: str = "params.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["train"]


def data_version() -> str:
    """The md5 that DVC stored for the raw dataset: identifies the exact data used."""
    return yaml.safe_load(RAW_DVC_FILE.read_text())["outs"][0]["md5"]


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
    X_train, y_train = train[["url"]], train["is_phishing"]
    X_valid, y_valid = valid[["url"]], valid["is_phishing"]

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as run:
        # 1. What produced this run: model, parameters, exact data
        mlflow.set_tags({"model_type": name, "data_version": data_version()})
        mlflow.log_params({"model": name, **{k: params[k] for k in MODEL_PARAMS[name]}})
        mlflow.log_input(mlflow.data.from_pandas(train, name="train"), context="training")
        mlflow.log_input(mlflow.data.from_pandas(valid, name="valid"), context="validation")

        # 2. Train and evaluate on the validation set
        pipeline = build_pipeline(name, params)
        pipeline.fit(X_train, y_train)
        metrics = evaluate(pipeline, X_valid, y_valid)
        mlflow.log_metrics(metrics)

        # 3. Confusion matrix as an image
        display = ConfusionMatrixDisplay.from_predictions(y_valid, pipeline.predict(X_valid))
        mlflow.log_figure(display.figure_, "confusion_matrix.png")

        # 4. The complete fitted pipeline (features + scaler + model)
        example = X_valid.head(3)
        signature = infer_signature(example, pipeline.predict_proba(example))
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=example,
            skops_trusted_types=TRUSTED_TYPES,
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({"model": name, **metrics}, indent=2))
    print(f"{name}: {metrics}")
    print(f"MLflow run: {run.info.run_id}")


if __name__ == "__main__":
    main()
