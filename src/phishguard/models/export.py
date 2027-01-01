"""Export the @champion model from MLflow into a self-contained serving bundle.

Run with (MLflow server started first):
    uv run --env-file .env python -m phishguard.models.export

Outputs: models/pipeline.joblib and models/model_info.json
The API and the Docker image only use these 2 files: no MLflow server and
no credentials are needed at serving time.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
from mlflow import MlflowClient

MODEL_NAME = "phishguard"
ALIAS = "champion"
OUT_DIR = Path("models")


def main() -> None:
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS)
    # Freeze the NUMBERED version: the alias can move later, the number never changes.
    model_uri = f"models:/{MODEL_NAME}/{version.version}"
    pipeline = mlflow.sklearn.load_model(model_uri)

    OUT_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, OUT_DIR / "pipeline.joblib")
    info = {
        "name": MODEL_NAME,
        "version": str(version.version),
        "run_id": version.run_id,
        "model_uri": model_uri,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (OUT_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"Exported {model_uri} to {OUT_DIR}/pipeline.joblib")


if __name__ == "__main__":
    main()
