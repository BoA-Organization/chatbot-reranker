from __future__ import annotations

import asyncio
import logging
import math
import os
import secrets
from contextlib import asynccontextmanager
from typing import Literal

import torch
import numpy as np
from fastapi import FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("reranker_server")

ENGLISH_MODEL = os.getenv("RERANKER_MODEL_EN", "BAAI/bge-reranker-v2-m3")
AMHARIC_MODEL = os.getenv("RERANKER_MODEL_AM", "rasyosef/reranker-amharic-base")
DEVICE = os.getenv("RERANKER_DEVICE", "cuda")
BATCH_SIZE = max(1, int(os.getenv("RERANKER_BATCH_SIZE", "16")))
MAX_DOCUMENTS = max(1, int(os.getenv("RERANKER_MAX_DOCUMENTS", "64")))
MAX_DOCUMENT_CHARS = max(1, int(os.getenv("RERANKER_MAX_DOCUMENT_CHARS", "20000")))
MAX_TOTAL_CHARS = max(1, int(os.getenv("RERANKER_MAX_TOTAL_CHARS", "200000")))
MAX_IN_FLIGHT = max(1, int(os.getenv("RERANKER_MAX_IN_FLIGHT", "8")))
QUEUE_TIMEOUT_SECONDS = max(
    0.1, float(os.getenv("RERANKER_QUEUE_TIMEOUT_SECONDS", "5"))
)
MODEL_MAX_LENGTH = max(1, int(os.getenv("RERANKER_MODEL_MAX_LENGTH", "512")))
API_KEY = os.getenv("RERANKER_API_KEY", "").strip()
ALLOW_UNAUTHENTICATED = os.getenv("RERANKER_ALLOW_UNAUTHENTICATED", "false").lower() in {
    "1",
    "true",
    "yes",
}
TRUST_REMOTE_CODE = os.getenv("RERANKER_TRUST_REMOTE_CODE", "false").lower() in {
    "1",
    "true",
    "yes",
}
ENGLISH_REVISION = os.getenv("RERANKER_REVISION_EN") or None
AMHARIC_REVISION = os.getenv("RERANKER_REVISION_AM") or None

MODELS: dict[str, CrossEncoder] = {}
INFERENCE_LOCK = asyncio.Lock()
IN_FLIGHT_LIMIT = asyncio.Semaphore(MAX_IN_FLIGHT)


class RerankRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    documents: list[str] = Field(min_length=1)
    language: Literal["en", "am"] = "en"


class RerankResponse(BaseModel):
    scores: list[float]
    model: str
    device: str


def _load_model(
    language: str, model_name: str, revision: str | None
) -> CrossEncoder:
    logger.info(
        "Loading reranker language=%s model=%s device=%s",
        language,
        model_name,
        DEVICE,
    )
    model = CrossEncoder(
        model_name,
        device=DEVICE,
        trust_remote_code=TRUST_REMOTE_CODE,
        revision=revision,
        max_length=MODEL_MAX_LENGTH,
    )
    model.predict(
        [("health check", "health check")],
        batch_size=1,
        show_progress_bar=False,
    )
    logger.info("Reranker ready language=%s model=%s", language, model_name)
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not API_KEY and not ALLOW_UNAUTHENTICATED:
        raise RuntimeError(
            "RERANKER_API_KEY is required; set "
            "RERANKER_ALLOW_UNAUTHENTICATED=true only on a trusted network"
        )
    if DEVICE.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "RERANKER_DEVICE is cuda but PyTorch cannot access an NVIDIA GPU"
        )

    MODELS["en"] = await asyncio.to_thread(
        _load_model, "en", ENGLISH_MODEL, ENGLISH_REVISION
    )
    MODELS["am"] = await asyncio.to_thread(
        _load_model, "am", AMHARIC_MODEL, AMHARIC_REVISION
    )
    yield
    MODELS.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="BOA GPU Reranker",
    version="1.0.0",
    lifespan=lifespan,
)


def _authorize(authorization: str | None) -> None:
    if not API_KEY:
        return
    expected = f"Bearer {API_KEY}"
    if authorization is None or not secrets.compare_digest(authorization, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid reranker API key",
        )


@app.get("/health")
async def health():
    return {
        "status": "ready" if set(MODELS) == {"en", "am"} else "loading",
        "device": DEVICE,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "models": {"en": ENGLISH_MODEL, "am": AMHARIC_MODEL},
        "loaded_languages": sorted(MODELS),
    }


@app.post("/rerank", response_model=RerankResponse)
async def rerank(
    request: RerankRequest,
    authorization: str | None = Header(default=None),
):
    _authorize(authorization)
    if len(request.documents) > MAX_DOCUMENTS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"At most {MAX_DOCUMENTS} documents are allowed per request",
        )

    query = request.query.strip()
    documents = [document.strip() for document in request.documents]
    if not query:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query must not be empty",
        )
    if any(not document for document in documents):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Documents must not be empty",
        )
    if any(len(document) > MAX_DOCUMENT_CHARS for document in documents):
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Each document is limited to {MAX_DOCUMENT_CHARS} characters",
        )
    total_chars = len(query) + sum(map(len, documents))
    if total_chars > MAX_TOTAL_CHARS:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Query and documents are limited to {MAX_TOTAL_CHARS} characters",
        )

    model = MODELS.get(request.language)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Reranker for language {request.language} is not ready",
        )

    try:
        await asyncio.wait_for(
            IN_FLIGHT_LIMIT.acquire(), timeout=QUEUE_TIMEOUT_SECONDS
        )
    except TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Reranker is busy; retry later",
            headers={"Retry-After": "1"},
        ) from None

    try:
        pairs = [(query, document) for document in documents]
        async with INFERENCE_LOCK:
            inference_task = asyncio.create_task(
                asyncio.to_thread(
                    model.predict,
                    pairs,
                    batch_size=BATCH_SIZE,
                    show_progress_bar=False,
                )
            )
            try:
                raw_scores = await asyncio.shield(inference_task)
            except asyncio.CancelledError:
                # A thread cannot be cancelled. Keep the GPU lock until it finishes.
                logger.warning("Client cancelled while inference was running")
                await asyncio.shield(inference_task)
                raise
    finally:
        IN_FLIGHT_LIMIT.release()

    scores = [float(score) for score in np.asarray(raw_scores).reshape(-1)]
    if len(scores) != len(documents) or any(not math.isfinite(score) for score in scores):
        logger.error(
            "Invalid model output language=%s documents=%s scores=%s",
            request.language,
            len(documents),
            len(scores),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Reranker returned invalid scores",
        )

    return RerankResponse(
        scores=scores,
        model=ENGLISH_MODEL if request.language == "en" else AMHARIC_MODEL,
        device=DEVICE,
    )
