"""FastAPI application for mango leaf disease classification."""

from __future__ import annotations

import asyncio
import os
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from predict import get_predictor


MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


class PredictionItem(BaseModel):
    class_name: str
    confidence: float


class PredictionResponse(BaseModel):
    class_name: str
    confidence: float
    top_predictions: list[PredictionItem]


app = FastAPI(
    title="Mango Leaf Disease API",
    description="Classify mango leaf images using a fine-tuned BEiT model.",
    version="1.0.0",
)

origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Mango Leaf Disease API", "docs": "/docs"}


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415, detail="Upload a JPEG, PNG, or WebP image."
        )

    contents = await file.read(MAX_IMAGE_BYTES + 1)
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

    try:
        with Image.open(BytesIO(contents)) as image:
            image.load()
            image_copy = image.copy()
            result = await asyncio.to_thread(
                lambda: get_predictor().predict(image_copy)
            )
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")
    except (FileNotFoundError, RuntimeError, KeyError) as exc:
        raise HTTPException(status_code=503, detail=f"Model is unavailable: {exc}")

    return PredictionResponse(
        class_name=result["class"],
        confidence=result["confidence"],
        top_predictions=[
            PredictionItem(
                class_name=item["class"], confidence=item["confidence"]
            )
            for item in result["top_predictions"]
        ],
    )
