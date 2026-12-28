"""Uruchomienie z katalogu backend/: python -m pytest"""
import cv2
import numpy as np
import pytest
from app import detector, readers
from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)
SAMPLE = readers.ROOT_DIR / "frontend" / "public" / "demo" / "04WH3753.jpg"
METHODS = {m["id"]: m for m in client.get("/api/methods").json()["methods"]}


def send(data: bytes, **form):
    return client.post("/api/predict", files={"image": ("a.jpg", data, "image/jpeg")}, data=form)


@pytest.mark.parametrize("method", ["cnn", "crnn", "reference"])
def test_reads_sample(method):
    result = send(SAMPLE.read_bytes(), method=method, model=METHODS[method]["models"][0]["id"])
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["text"] == "04WH3753"
    assert "".join(c["char"] for c in body["chars"]) == body["text"]


@pytest.mark.parametrize("method,model", [(m["id"], x["id"]) for m in METHODS.values() for x in m["models"]])
def test_every_listed_model_loads(method, model):
    assert send(SAMPLE.read_bytes(), method=method, model=model).status_code == 200


def test_heuristic_mode_picks_highest_heuristic_score():
    body = send(SAMPLE.read_bytes(), method="cnn", model=METHODS["cnn"]["models"][0]["id"], mode="heuristic").json()
    assert body["variant"] == max(body["variants"], key=lambda v: v["heuristic"])["name"]
    assert len(body["variants"]) == 16


def test_blank_image_gives_empty_text_not_error():
    blank = cv2.imencode(".png", np.full((60, 200, 3), 255, np.uint8))[1].tobytes()
    for method in ("cnn", "crnn", "reference"):
        assert send(blank, method=method, model=METHODS[method]["models"][0]["id"]).status_code == 200


def test_bad_input():
    assert send(b"to nie obraz", method="crnn", model="base").status_code == 400
    assert send(SAMPLE.read_bytes(), method="crnn", model="../../x").status_code == 404
    assert send(SAMPLE.read_bytes(), method="inna", model="base").status_code == 404
    assert send(SAMPLE.read_bytes(), method="crnn", model="base", source="scene").status_code == 501


def test_detector_slot(monkeypatch):
    """Punkt podłączenia YOLO: dowolny detektor zwracający prostokąt działa bez innych zmian."""
    plate = cv2.imread(str(SAMPLE))
    h, w = plate.shape[:2]
    scene = np.full((h + 200, w + 300, 3), 90, np.uint8)
    scene[120:120 + h, 150:150 + w] = plate

    class Fake:
        name = "test"

        def detect(self, image):
            return detector.Detection(150, 120, w, h, 0.9)

    monkeypatch.setattr(detector, "load_detector", lambda: Fake())
    data = cv2.imencode(".png", scene)[1].tobytes()
    body = send(data, method="cnn", model=METHODS["cnn"]["models"][0]["id"], source="scene").json()
    assert body["text"] == "04WH3753"
    assert body["detection"]["x"] == 150
    assert all(b["x"] >= 150 and b["y"] >= 120 for b in body["boxes"])
