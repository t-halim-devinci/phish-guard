"""Start a local MLflow server backed by the shared Neon DB and B2 bucket.

Works the same on Windows, Linux and macOS:
    uv run --env-file .env python scripts/start_mlflow.py
Stop it with Ctrl+C.
"""

import os
import subprocess
import sys

REQUIRED = [
    "MLFLOW_BACKEND_STORE_URI",
    "B2_BUCKET",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "MLFLOW_S3_ENDPOINT_URL",
]

missing = [name for name in REQUIRED if not os.environ.get(name)]
if missing:
    sys.exit(
        f"Missing environment variables: {', '.join(missing)}\n"
        "Fill them in .env and start with: uv run --env-file .env python scripts/start_mlflow.py"
    )

cmd = [
    sys.executable,
    "-m",
    "mlflow",
    "server",
    "--backend-store-uri",
    os.environ["MLFLOW_BACKEND_STORE_URI"],
    "--artifacts-destination",
    f"s3://{os.environ['B2_BUCKET']}/mlflow",
    "--host",
    "127.0.0.1",
    "--port",
    "5000",
    "--workers",
    "1",
]

print("MLflow UI: http://127.0.0.1:5000  (Ctrl+C to stop)")
sys.exit(subprocess.run(cmd).returncode)
