"""Web demo: upload an ID document image, get a forgery score, the suspicious field and a heatmap.

Run from the project root:
    uvicorn app.main:app --reload
then open http://127.0.0.1:8000
"""
from __future__ import annotations

import base64
import io
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from src.inference.predictor import FieldPatchCorePredictor, render_overlay

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

app = FastAPI(title="ID Forgery Anomaly Detection")


@lru_cache(maxsize=1)
def get_predictor() -> FieldPatchCorePredictor:
    return FieldPatchCorePredictor()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/doc-types")
def doc_types() -> dict:
    return {"doc_types": get_predictor().doc_types()}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), doc_type: str = Form(...)) -> dict:
    predictor = get_predictor()
    if doc_type not in predictor.doc_types():
        raise HTTPException(400, f"Unknown document type: {doc_type}")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is larger than 15 MB")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "The file is not a readable image")

    result = predictor.predict(image, doc_type)
    buffer = io.BytesIO()
    render_overlay(image, result).save(buffer, "PNG")
    return {
        "doc_type": doc_type,
        "suspicious": bool(result["suspicious"]),
        "score": round(result["score"], 3),
        "threshold": round(result["threshold"], 3),
        "top_field": result["top_field"],
        "field_scores": result["field_scores"],
        "overlay_png": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }
