import asyncio

import mlflow.sklearn
import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from prometheus_client import Counter

from autonoma.core.config import settings
from autonoma.serving.schemas import (
    LabelRequest,
    PredictRequest,
    PredictResponse,
)

router = APIRouter(tags=["predict"])

# Read by the "Prediction Distribution" panel of the Grafana dashboard.
PREDICTIONS = Counter("autonoma_predictions", "Predictions served", ["prediction"])

MODEL_NAME = "AutonomaElec2"
MODEL_ALIAS = "champion"


def load_model():
    """Load the champion Elec2 model from the MLflow registry."""
    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    return mlflow.sklearn.load_model(model_uri)


def get_background_tasks(request: Request) -> set[asyncio.Task]:
    """Get or initialize the application's background task collection."""
    tasks = getattr(request.app.state, "label_tasks", None)

    if tasks is None:
        tasks = set()
        request.app.state.label_tasks = tasks

    return tasks


async def delayed_label_ingestion(
    prediction_store,
    record_index: int,
    true_label: int,
    delay: float,
):
    """Ingest the true label after the configured delay."""
    if delay > 0:
        await asyncio.sleep(delay)

    ingested = prediction_store.ingest_label(
        record_index=record_index,
        true_label=true_label,
    )

    if not ingested:
        raise RuntimeError(f"Failed to ingest label for record_index {record_index}")


@router.post("/predict", response_model=PredictResponse)
async def predict(
    request: PredictRequest,
    http_request: Request,
) -> PredictResponse:
    model = getattr(http_request.app.state, "model", None)

    if model is None:
        model = load_model()
        http_request.app.state.model = model

    features = pd.DataFrame([request.features])

    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    confidence = float(max(probabilities))

    record_index = request.record_index

    prediction_store = getattr(
        http_request.app.state,
        "prediction_store",
        None,
    )

    if prediction_store is not None and record_index is not None:
        prediction_store.log_prediction(
            record_index=record_index,
            features=request.features,
            prediction=prediction,
            confidence=confidence,
        )

    PREDICTIONS.labels(prediction=str(prediction)).inc()

    return PredictResponse(
        prediction=prediction,
        confidence=confidence,
        model_version=f"{MODEL_NAME}@{MODEL_ALIAS}",
    )


@router.post("/label")
async def ingest_label(
    request: LabelRequest,
    http_request: Request,
):
    prediction_store = getattr(
        http_request.app.state,
        "prediction_store",
        None,
    )

    if prediction_store is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction storage is unavailable",
        )

    # Verify that the corresponding prediction exists before scheduling.
    existing_prediction = prediction_store.get_prediction(request.record_index)

    if existing_prediction is None:
        raise HTTPException(
            status_code=404,
            detail=(f"No prediction found for record_index {request.record_index}"),
        )

    delay = settings.label_delay_seconds

    task = asyncio.create_task(
        delayed_label_ingestion(
            prediction_store=prediction_store,
            record_index=request.record_index,
            true_label=request.true_label,
            delay=delay,
        )
    )

    tasks = get_background_tasks(http_request)
    tasks.add(task)
    task.add_done_callback(tasks.discard)

    return {
        "status": "label scheduled",
        "record_index": request.record_index,
        "delay_seconds": delay,
    }
