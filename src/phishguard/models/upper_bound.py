"""Upper-bound experiment: how good could a model be with ALL the dataset's features?

The dataset has 50 precomputed numeric features, many of them computed from the web
page (lines of code, images, forms...). The API only receives a URL, so it can't use
them: this model is logged to MLflow for comparison and is never registered or deployed.

Run with (MLflow server started first):
    uv run --env-file .env python -m phishguard.models.upper_bound
"""

import mlflow
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from phishguard.data.split import RAW_PATH
from phishguard.features.url_features import FEATURE_NAMES
from phishguard.models.train import (
    DATA_DIR,
    build_pipeline,
    evaluate,
    load_params,
    make_model,
)

EXPERIMENT = "phishguard-upper-bound"
MODEL = "random_forest"

# Text columns and the label are not numeric features.
NOT_FEATURES = ["FILENAME", "URL", "Domain", "TLD", "Title", "label"]


def dataset_features(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per URL with the dataset's numeric feature columns, indexed by URL."""
    raw = raw.drop_duplicates(subset="URL").set_index("URL")
    return raw.drop(columns=[c for c in NOT_FEATURES if c != "URL"])


def with_dataset_features(split: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Our split (url, is_phishing) + the dataset's features for the same URLs."""
    return split.join(features, on="url", how="inner")


def run(
    name: str,
    pipeline,
    X_train,
    y_train,
    X_test,
    y_test,
    n_features: int,
) -> dict:
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"features": name, "deployable": "false"})
        mlflow.log_params({"model": MODEL, "n_features": n_features})

        pipeline.fit(X_train, y_train)
        metrics = evaluate(pipeline, X_test, y_test)
        mlflow.log_metrics(metrics)

    print(f"{name}: {n_features} features -> {metrics}")
    return metrics


def main() -> None:
    params = load_params()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    features = dataset_features(pd.read_csv(RAW_PATH, encoding="utf-8-sig"))

    train_full = with_dataset_features(train, features)
    test_full = with_dataset_features(test, features)

    columns = list(features.columns)

    mlflow.set_experiment(EXPERIMENT)

    # 1. What we deploy: our features computed from the URL only.
    url_only = build_pipeline(MODEL, params)

    X_train = train[["url"]]
    X_test = test[["url"]]

    run(
        "url_only",
        url_only,
        X_train,
        train["is_phishing"],
        X_test,
        test["is_phishing"],
        n_features=len(FEATURE_NAMES),
    )

    # 2. Upper bound: all the dataset's features (URL + web page content).
    full = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", make_model(MODEL, params)),
        ]
    )

    X_train = train_full[columns]
    X_test = test_full[columns]

    run(
        "all_dataset_features",
        full,
        X_train,
        train_full["is_phishing"],
        X_test,
        test_full["is_phishing"],
        n_features=len(columns),
    )


if __name__ == "__main__":
    main()
