"""Load the @champion model from the registry in a fresh process and predict.

Proves that what is registered can be used without the training code's variables.
Run with: uv run --env-file .env python -m phishguard.models.check_champion
"""

import mlflow
import pandas as pd
from mlflow import MlflowClient

MODEL_URI = "models:/phishguard@champion"
URLS = [
    "https://www.wikipedia.org",
    "http://paypal-verify-account.com/login",
    "http://192.168.10.5/secure/update",
]


def main() -> None:
    version = MlflowClient().get_model_version_by_alias("phishguard", "champion")
    print(f"@champion -> version {version.version} (run {version.run_id})")

    model = mlflow.sklearn.load_model(MODEL_URI)
    proba = model.predict_proba(pd.DataFrame({"url": URLS}))[:, 1]
    for url, p in zip(URLS, proba, strict=True):
        print(f"{p:.3f} {'PHISHING ' if p >= 0.5 else 'legit    '} {url}")


if __name__ == "__main__":
    main()
