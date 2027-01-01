"""Register the best MLflow run as a model version and point the 'champion' alias to it.

Run with (MLflow server started first):
    uv run --env-file .env python -m phishguard.models.register (best run by F1)
    uv run --env-file .env python -m phishguard.models.register --run-id <id>
"""

import argparse

import mlflow
from mlflow import MlflowClient

EXPERIMENT = "phishguard"
MODEL_NAME = "phishguard"
ALIAS = "champion"
METRIC = "f1"


def best_run(experiment: str = EXPERIMENT, metric: str = METRIC) -> tuple[str, float]:
    """Return (run_id, score) of the finished run with the highest metric."""
    runs = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
    )
    if runs.empty:
        raise SystemExit(f"No finished run in experiment '{experiment}': train a model first.")
    return runs.iloc[0]["run_id"], runs.iloc[0][f"metrics.{metric}"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", help="register this run instead of the best one")
    args = parser.parse_args()

    if args.run_id:
        run_id = args.run_id
        print(f"Registering run {run_id}")
    else:
        run_id, score = best_run()
        print(f"Best run: {run_id} ({METRIC} = {score})")

    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    MlflowClient().set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
    print(f"Registered {MODEL_NAME} version {version.version} and set alias @{ALIAS}")


if __name__ == "__main__":
    main()
