# PhishGuard

![CI](https://github.com/t-halim-devinci/phish-guard/actions/workflows/ci.yml/badge.svg)

Phishing URL detection, built as an end-to-end MLOps project.

You send a URL to an API, and PhishGuard answers whether it looks like a phishing link:

```http
POST /predict
{"url": "http://secure-login.paypa1-verify.com/account"}
```

```json
{"is_phishing": true, "probability": 0.94, "model_version": "1"}
```

The goal of the project to produce MLOps workflow: data versioning, validation, experiment tracking, testing, CI/CD, containerized serving, Kubernetes deployment and monitoring.

## Dataset

We use the **[PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)** (UCI Machine Learning Repository).

- 235,795 URLs: 134,850 legitimate and 100,945 phishing
- 54 features extracted from the URL and from the web page's source code
- Target: `label` (1 = legitimate, 0 = phishing)

**We only use the `URL` and `label` columns.** Instead of relying on the precomputed features, we extract our own features directly from the URL string, for example:

- length, number of dots, digits, hyphens and special characters
- `@` symbol, IP address used as host, number of subdomains
- character entropy, TLD, HTTPS or not
- suspicious keywords (`login`, `verify`, `secure`…)

This choice keeps serving simple: the API only needs a URL, with no need to download the web page. The same feature code is used for training and for the API, so the model sees the same inputs in both places.

The raw data is not stored in Git. It is versioned with DVC and stored on Backblaze B2 (DVC + MLflow artifacts) and Neon (MLflow runs)

## Architecture

```
Raw data (DVC + Backblaze B2 (DVC + MLflow artifacts) and Neon (MLflow runs) )
  → split → validation → feature extraction + training
  → MLflow (experiment tracking + model registry)
  → FastAPI → Docker → Kubernetes (kind)
  → Prometheus + Grafana (monitoring)

GitHub Actions: lint, tests, security scans, Docker build
```

## Tech stack

| Area | Tools |
|---|---|
| Environment | uv, Python |
| Data versioning | DVC, Backblaze B2 (DVC + MLflow artifacts) and Neon (MLflow runs) |
| Data validation | pandera |
| Modeling | scikit-learn |
| Experiment tracking | MLflow (hosted on Backblaze B2 (DVC + MLflow artifacts) and Neon (MLflow runs)) |
| Code quality | ruff, pre-commit, pytest |
| CI/CD & security | GitHub Actions, pip-audit, gitleaks, Dependabot, Trivy |
| Serving | FastAPI, Docker |
| Deployment | Kubernetes (kind) |
| Monitoring | Prometheus, Grafana |

## Development

```bash
uv run pre-commit install    # once: run checks before every commit
uv run ruff format .         # format
uv run ruff check --fix .    # lint
uv run pytest --cov          # tests + coverage (min 60%)
```

CI (GitHub Actions) runs lint and tests on every pull request.
`main` is protected: a PR needs 1 approval and green CI.

Security checks in CI: `pip-audit` (vulnerable dependencies) and Gitleaks (committed secrets).
Dependabot proposes updates every week. See [SECURITY.md](SECURITY.md).

## Team

| Member | Role |
|---|---|
| John | Data & reproducibility |
| Ajay | Features & ML |
| Zain | Quality, CI/CD & security |
| Halim | Serving, Kubernetes & monitoring |

## Getting started

bash
git clone https://github.com/t-halim-devinci/phish-guard.git
cd phish-guard
uv sync
uv run pytest


### Get the data
1. Copy .env.example to .env and fill in the credentials (ask the team).
2. Pull the dataset:
bash
uv run --env-file .env dvc pull

### Prepare the data
```bash
uv run python -m phishguard.data.eda # report in reports/eda/
uv run python -m phishguard.data.split # clean + split into data/processed/
uv run python -m phishguard.data.validation # check the splits (exit 1 if invalid)
```
Target: `is_phishing` (1 = phishing). The raw `label` column is inverted (1 = legitimate).

### Features
The full list of features is `FEATURE_NAMES` in `src/phishguard/features/url_features.py`.
The same function is used for training and by the API, so features are always computed the same way

`tests/test_feature_parity.py` compares our features with the dataset's own columns on 5,000 rows:
IP host, HTTPS, domain length, TLD length and digits agree on at least 99% of rows. Known
differences: the dataset's `URLLength` is often one less than ours, and it counts the dots of
an IP address as subdomains.

## MLFLOW
```bash
uv run --env-file .env python scripts/start_mlflow.py
```

## API
```bash
uv run uvicorn phishguard.api.main:app --reload
```

| Endpoint | Description |
|---|---|
| `GET /health` | liveness: the process is running |
| `GET /ready` | readiness: the model is loaded |
| `POST /predict` | `{"url": "..."}` → `is_phishing`, `probability`, `model_version` |
Interactive docs: http://127.0.0.1:8000/docs.

To serve the current champion, export it from the MLflow registry first:
```bash
uv run --env-file .env python -m phishguard.models.export # writes models/pipeline.joblib
```
Without an exported model, the API falls back to a dummy model (`model_version: "dummy"`).

## Docker
```bash
docker build -t phishguard-api:v1 .
docker run --rm -p 127.0.0.1:8001:8000 phishguard-api:v1
```
The image only installs the API dependencies (`uv sync --no-default-groups`): MLflow and DVC
are in the `pipeline` group and stay out of it. It runs as a non-root user.

## Kubernetes (kind)
```bash
kind create cluster --name phishguard
docker build -t phishguard-api:v1 .
kind load docker-image phishguard-api:v1 --name phishguard
kubectl create namespace phishguard
kubectl -n phishguard apply -f k8s/
kubectl -n phishguard port-forward service/phishguard-api 8002:80
```

2 replicas behind a Service, readiness probe on `/ready`, liveness probe on `/health`.
The decision threshold comes from the ConfigMap (`PHISHING_THRESHOLD`).
## Training

```bash
uv run --env-file .env python scripts/start_mlflow.py # terminal 1
uv run --env-file .env python -m phishguard.models.train --model logreg # terminal 2
uv run --env-file .env python -m phishguard.models.register # best run -> @champion
```

Models: `dummy`, `logreg`, `random_forest` (parameters in `params.yaml`). Each run logs its
parameters, metrics, data version and model to MLflow. The best run by f1 is registered as
`phishguard` with the alias `@champion`.


## Reproduce the pipeline

Start the shared MLflow server in terminal 1:

```bash
uv run --env-file .env python scripts/start_mlflow.py
```

Run the DVC pipeline in terminal 2:

```bash
uv run --env-file .env dvc repro
```

View metrics:

```bash
uv run dvc metrics show
```

View the pipeline:

```bash
uv run dvc dag
```

## Traffic generator
```bash
uv run python -m phishguard.monitoring.traffic --n 300 # normal traffic
uv run python -m phishguard.monitoring.traffic --n 600 --phishing-share 0.95 # phishing wave
```
Sends test-set URLs to `--api` (default `http://127.0.0.1:8002`, the Kubernetes port-forward).

## Limitations

- **Dataset bias:** every legitimate URL is `https://www.` + a domain with no path, so simple URL features separate the classes almost perfectly. Real-world scores would be lower.
- **Upper bound:** with the dataset's 50 features (many computed from the web page), the same random forest reaches F1 = 1.0 on the test set, vs 0.9976 with our 18 URL features (`python -m phishguard.models.upper_bound`, MLflow experiment `phishguard-upper-bound`).
  We don't serve it: the API would have to download each page.

