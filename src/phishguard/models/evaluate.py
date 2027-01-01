"""Evaluate the trained model on the held-out test set (never used for training or choices).

Run with: uv run python -m phishguard.models.evaluate
Outputs: reports/test_metrics.json
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from phishguard.models.train import MODEL_PATH, evaluate

TEST_PATH = Path("data/processed/test.csv")
METRICS_PATH = Path("reports/test_metrics.json")


def main() -> None:
    pipeline = joblib.load(MODEL_PATH)
    test = pd.read_csv(TEST_PATH)

    metrics = evaluate(
        pipeline,
        test[["url"]],
        test["is_phishing"],
    )

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"test: {metrics}")


if __name__ == "__main__":
    main()
