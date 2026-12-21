"""FastAPI service that scores a window of robot readings with the registered champion model.

Run locally: uv run uvicorn cobot.api.main:app   (needs a registry with a champion; see docs/api.md)
"""

import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

from cobot.api.schemas import HealthResponse, PredictRequest, PredictResponse
from cobot.config import load_config
from cobot.registry import CHAMPION, THRESHOLD_TAG, registered_name

logger = logging.getLogger("cobot.api")

TARGET = "protective_stop"
# The training data is one continuous recording, so a request is treated as a single session.
SESSION_ID = 0


@dataclass(frozen=True)
class Predictor:
    """A fitted pipeline (raw readings in, probabilities out) plus what the registry knows of it."""

    name: str
    version: str
    threshold: float
    pipeline: Pipeline


Loader = Callable[[], Predictor]


def load_champion() -> Predictor:
    """Load the registry's current champion for the protective-stop model."""
    cfg = load_config()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or cfg.mlflow.resolved_uri)
    name = registered_name(cfg.mlflow.registered_model_prefix, TARGET)
    version = MlflowClient().get_model_version_by_alias(name, CHAMPION)
    if THRESHOLD_TAG not in version.tags:
        raise RuntimeError(f"{name} v{version.version} has no {THRESHOLD_TAG!r} tag; retrain it.")
    pipeline = mlflow.sklearn.load_model(f"models:/{name}@{CHAMPION}")
    return Predictor(name, version.version, float(version.tags[THRESHOLD_TAG]), pipeline)


def create_app(loader: Loader = load_champion) -> FastAPI:
    """Build the app. The loader is injectable so tests don't need an MLflow server."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = None
        try:
            app.state.predictor = loader()
        except Exception:  # the service still starts, and /health reports that it isn't ready
            logger.exception("Could not load the %s model", CHAMPION)
        yield

    app = FastAPI(
        title="cobot-fault-prediction",
        description="Early warning for protective stops on a UR3 cobot.",
        lifespan=lifespan,
    )

    def predictor() -> Predictor:
        loaded = app.state.predictor
        if loaded is None:
            raise HTTPException(status_code=503, detail="The model is not loaded yet.")
        return loaded

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        loaded = predictor()
        return HealthResponse(status="ok", model=loaded.name, model_version=loaded.version)

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        loaded = predictor()
        frame = pd.DataFrame([r.model_dump() for r in request.readings])
        frame.insert(0, "session_id", SESSION_ID)
        probability = float(loaded.pipeline.predict_proba(frame)[-1, 1])
        return PredictResponse(
            probability=probability,
            alert=probability >= loaded.threshold,
            threshold=loaded.threshold,
            model_version=loaded.version,
        )

    return app


app = create_app()
