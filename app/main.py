"""Web demo: choose an example card or upload a document image, get a verdict and the suspicious field.

Run from the project root (after bash scripts/setup_demo.sh):
    bash scripts/run_demo.sh
"""
from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.inference.predictor import FieldPatchCorePredictor

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
GALLERY = ROOT / "data" / "idnet_demo" / "gallery.json"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

app = FastAPI(title="ID Forgery Anomaly Detection")
app.mount("/fonts", StaticFiles(directory=ROOT / "assets" / "fonts"), name="fonts")


@lru_cache(maxsize=1)
def get_predictor() -> FieldPatchCorePredictor:
    return FieldPatchCorePredictor()


@lru_cache(maxsize=1)
def gallery() -> dict[str, dict]:
    """Example images by id, those whose image and model exist on this computer."""
    if not GALLERY.exists():
        return {}
    models = get_predictor().doc_types()
    items = json.loads(GALLERY.read_text(encoding="utf-8"))
    return {item["id"]: item for item in items if item["doc_type"] in models and (ROOT / item["image"]).exists()}


def example(item_id: str) -> dict:
    if item_id not in gallery():
        raise HTTPException(404, "Unknown example")
    return gallery()[item_id]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/doc-types")
def doc_types() -> dict:
    return {"doc_types": get_predictor().doc_types()}


@app.get("/api/gallery")
def examples() -> dict:
    """The examples without the answer, which is only sent on request."""
    return {"items": [{"id": i["id"], "doc_type": i["doc_type"]} for i in gallery().values()]}


@app.get("/api/gallery/{item_id}/image")
def example_image(item_id: str) -> FileResponse:
    return FileResponse(ROOT / example(item_id)["image"], headers={"Cache-Control": "no-cache"})


@app.get("/api/gallery/{item_id}/original")
def example_original(item_id: str) -> FileResponse:
    item = example(item_id)
    if not item["original"]:
        raise HTTPException(404, "No original for this example")
    return FileResponse(ROOT / item["original"], headers={"Cache-Control": "no-cache"})


@app.get("/api/gallery/{item_id}/answer")
def example_answer(item_id: str) -> dict:
    item = example(item_id)
    return {"forged": item["forged"], "kind": item["kind"], "fields": item["fields"], "has_original": bool(item["original"])}


@app.post("/api/predict")
def predict(file: UploadFile | None = File(None), doc_type: str = Form(""), example_id: str = Form("")) -> dict:
    predictor = get_predictor()
    if example_id:
        item = example(example_id)
        doc_type, image = item["doc_type"], Image.open(ROOT / item["image"])
    elif file is not None:
        if doc_type not in predictor.doc_types():
            raise HTTPException(400, f"Unknown document type: {doc_type}")
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Image is larger than 15 MB")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "The file is not a readable image")
    else:
        raise HTTPException(400, "Send an image or the id of an example")

    result = predictor.predict(image, doc_type)
    h, w = result["map_size"]
    fields = []
    for name, score in result["field_scores"].items():
        x0, y0, x1, y1 = result["boxes"][name]
        fields.append({"name": name, "score": score, "box": [x0 / w, y0 / h, x1 / w, y1 / h]})
    return {"doc_type": doc_type, "suspicious": bool(result["suspicious"]), "score": round(result["score"], 3),
            "threshold": round(result["threshold"], 3), "top_field": result["top_field"], "fields": fields}
