"""API odczytu tablic rejestracyjnych. Po zbudowaniu frontendu (npm run build) serwuje też stronę."""
from io import BytesIO
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import detector, readers

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000

app = FastAPI(
    title="License Plate Recognition API",
    version="0.2.0",
    description="Odczyt numerów tablic rejestracyjnych: CNN z segmentacją, CRNN i fast-plate-ocr.",
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/api/methods")
def methods():
    found = detector.load_detector()
    return {"methods": readers.list_methods(),
            "detector": {"available": found is not None, "name": found.name if found else None}}


def decode(data: bytes) -> np.ndarray:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Plik jest większy niż 10 MB.")
    try:
        width, height = Image.open(BytesIO(data)).size       # sam nagłówek, bez dekodowania pikseli
    except (OSError, Image.DecompressionBombError):
        raise HTTPException(400, "Nie udało się odczytać obrazu. Użyj pliku JPG, PNG lub WEBP.") from None
    if width * height > MAX_PIXELS:
        raise HTTPException(413, "Obraz ma zbyt dużą rozdzielczość.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Nie udało się odczytać obrazu. Użyj pliku JPG, PNG lub WEBP.")
    return image


@app.post("/api/predict")
def predict(
    image: UploadFile = File(),
    method: str = Form(),
    model: str = Form(),
    seed: int | None = Form(None),
    mode: Literal["rerank", "heuristic"] = Form("rerank"),
    source: Literal["plate", "scene"] = Form("plate"),
):
    """source: plate - wycięta tablica, scene - zdjęcie całego auta (wymaga detektora)."""
    picture = decode(image.file.read(MAX_BYTES + 1))
    height, width = picture.shape[:2]

    detection = None
    if source == "scene":
        found = detector.load_detector()
        if found is None:
            raise HTTPException(501, "Detekcja tablicy (YOLO) nie jest jeszcze dostępna.")
        detection = found.detect(picture)
        if detection is None:
            raise HTTPException(422, "Nie znaleziono tablicy na zdjęciu.")
        picture = picture[detection.y:detection.y + detection.h, detection.x:detection.x + detection.w]

    try:
        result = readers.read_plate(picture, method, model, seed, mode)
    except readers.UnknownModel as error:
        raise HTTPException(404, str(error)) from None

    if detection is not None:                                # ramki znaków względem całego zdjęcia
        for box in result.get("boxes", []):
            box["x"] += detection.x
            box["y"] += detection.y
    return {**result, "width": width, "height": height,
            "detection": vars(detection) if detection else None}


DIST = readers.ROOT_DIR / "frontend" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
else:
    @app.get("/")
    def root():
        return {"message": "License Plate Recognition API"}
