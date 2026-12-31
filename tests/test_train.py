import joblib
import pytest

from phishguard.models.train import build_pipeline, evaluate, make_model

PARAMS = {"seed": 42, "alpha": 1.0, "max_iter": 1000, "n_estimators": 10, "max_depth": 3}


@pytest.mark.parametrize("name", ["dummy", "logreg", "random_forest"])
def test_probabilities_are_valid(sample_df, name):
    """Probability contract: shape (n, 2), between 0 and 1, rows sum to 1."""
    pipeline = build_pipeline(name, PARAMS).fit(sample_df[["url"]], sample_df["is_phishing"])
    proba = pipeline.predict_proba(sample_df[["url"]])
    assert proba.shape == (len(sample_df), 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert proba.sum(axis=1) == pytest.approx(1.0)


def test_saved_pipeline_gives_same_predictions(sample_df, tmp_path):
    """Serialization contract: a reloaded pipeline behaves exactly like the original."""
    pipeline = build_pipeline("logreg", PARAMS).fit(sample_df[["url"]], sample_df["is_phishing"])
    path = tmp_path / "pipeline.joblib"
    joblib.dump(pipeline, path)
    reloaded = joblib.load(path)
    X = sample_df[["url"]]
    assert (reloaded.predict_proba(X) == pipeline.predict_proba(X)).all()


def test_evaluate_returns_all_metrics(sample_df):
    pipeline = build_pipeline("logreg", PARAMS).fit(sample_df[["url"]], sample_df["is_phishing"])
    metrics = evaluate(pipeline, sample_df[["url"]], sample_df["is_phishing"])
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0 <= value <= 1 for value in metrics.values())


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        make_model("svm", PARAMS)
