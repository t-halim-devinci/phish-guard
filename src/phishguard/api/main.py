"""PhishGuard API: send a URL, get a phishing prediction.
Run with: uv run uvicorn phishguard.api.main:app --reload
Docs at: http://127.0.0.1:8000/docs
"""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/pipeline.joblib")
# Decision threshold: configurable without rebuilding the image (Kubernetes ConfigMap)
THRESHOLD = float(os.getenv("PHISHING_THRESHOLD", "0.5"))
MODEL_INFO_PATH = Path("models/model_info.json")


class DummyModel:
    """Placeholder until the real model exists.
    Same interface as an sklearn Pipeline: predict_proba(DataFrame with 'url').
    Column 1 of the result = probability of phishing.
    """

    version = "dummy"

    def predict_proba(self, X: pd.DataFrame):
        words = ["login", "verify", "secure", "account"]
        probs = []
        for url in X["url"]:
            p = 0.9 if any(word in url.lower() for word in words) else 0.1
            probs.append([1 - p, p])
        return probs


def load_model():
    """Load the exported champion (pipeline.joblib + model_info.json), else the dummy model."""
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
        version = "unknown"
        if MODEL_INFO_PATH.exists():
            info = json.loads(MODEL_INFO_PATH.read_text())
            version = f"{info['name']}-v{info['version']}"
        return model, version
    model = DummyModel()
    return model, model.version


# Holds the loaded model while the app is running
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"], state["model_version"] = load_model()  # runs once at startup
    yield
    state.clear()  # runs at shutdown


app = FastAPI(title="PhishGuard API", version="0.1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048, examples=["http://paypal-verify.com/login"])


class PredictResponse(BaseModel):
    is_phishing: bool
    probability: float
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if "model" not in state:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ready", "model_version": state["model_version"]}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    url = request.url.strip()
    if not url:
        raise HTTPException(status_code=422, detail="url must not be blank")
    X = pd.DataFrame({"url": [url]})
    probability = float(state["model"].predict_proba(X)[0][1])
    return PredictResponse(
        is_phishing=probability >= THRESHOLD,
        probability=round(probability, 4),
        model_version=state["model_version"],
    )
