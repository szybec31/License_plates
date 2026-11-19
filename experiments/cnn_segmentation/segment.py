"""Segmentacja tablicy rejestracyjnej na pojedyncze znaki klasycznymi metodami (OpenCV).

Etapy:
1. skala szarości, skalowanie do stałej wysokości, CLAHE,
2. binaryzacja w kilku wariantach (Otsu / adaptacyjna z różnym oknem, obie polaryzacje,
   z usunięciem poziomych linii ramki i bez),
3. komponenty spójne i odrzucenie kandydatów o nieznakowych wymiarach oraz niebieskich pasów,
4. wybór największej grupy kandydatów o podobnej wysokości leżących w jednej linii,
5. sklejenie rozbitych znaków i rozcięcie zlepionych,
6. wybór wariantu binaryzacji z najlepiej ocenioną grupą (group_score).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


WORK_HEIGHT = 120


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self):
        return self.x + self.w

    @property
    def y2(self):
        return self.y + self.h

    @property
    def cy(self):
        return self.y + self.h / 2

    def union(self, other: "Box") -> "Box":
        x, y = min(self.x, other.x), min(self.y, other.y)
        return Box(x, y, max(self.x2, other.x2) - x, max(self.y2, other.y2) - y)


@dataclass
class Segmentation:
    boxes: list[Box]          # ramki znaków we współrzędnych oryginalnego obrazu
    binary: np.ndarray        # wybrana binaryzacja (w rozdzielczości roboczej)
    scale: float              # skala: obraz roboczy / oryginał
    variant: str = ""
    candidates: list[Box] = field(default_factory=list)
    score: float = 0.0        # ocena group_score wybranej grupy


def preprocess(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Skala szarości, stała wysokość robocza, wyrównanie kontrastu oraz maska niebieskich pasów."""
    scale = WORK_HEIGHT / image.shape[0]
    size = (max(1, round(image.shape[1] * scale)), WORK_HEIGHT)
    image = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)

    if image.ndim == 2:
        gray, blue = image, np.zeros_like(image)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blue = blue_mask(image)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray, blue, scale


def blue_mask(image: np.ndarray) -> np.ndarray:
    """Maska nasyconego niebieskiego (pasek UE, naklejki departamentów).

    Gdy niebieski zajmuje dużą część obrazu (np. całe zdjęcie z niebieskim zabarwieniem),
    maska jest pomijana, żeby nie usunąć samych znaków.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (95, 100, 80), (130, 255, 255))
    if mask.mean() / 255 > 0.35:
        return np.zeros_like(mask)
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def remove_horizontal_lines(binary: np.ndarray) -> np.ndarray:
    """Usuwa długie poziome linie (krawędzie ramki), które często sklejają się ze znakami."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, binary.shape[1] // 5), 1))
    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    return cv2.bitwise_and(binary, cv2.bitwise_not(lines))


def binarizations(gray: np.ndarray) -> dict[str, np.ndarray]:
    """Warianty binaryzacji; znaki zawsze białe (255) na czarnym tle."""
    thresholds = {}
    _, thresholds["otsu"] = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for block in (21, 41, 81):
        thresholds[f"adaptive{block}"] = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 0)

    variants = {}
    for name, binary in thresholds.items():
        for polarity, oriented in [("dark", cv2.bitwise_not(binary)),   # ciemne znaki na jasnym tle
                                   ("light", binary)]:                  # jasne znaki na ciemnym tle
            variants[f"{name}_{polarity}"] = oriented
            variants[f"{name}_{polarity}_nolines"] = remove_horizontal_lines(oriented)

    return variants


def find_candidates(binary: np.ndarray, blue: np.ndarray) -> list[Box]:
    """Komponenty spójne o wymiarach pasujących do znaku."""
    height, width = binary.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    boxes = []
    for x, y, w, h, area in stats[1:]:
        if not 0.2 * height <= h <= 0.95 * height:
            continue
        if not 0.08 <= w / h <= 1.2:
            continue
        if area < 0.15 * w * h:   # cienkie ramki, kreski
            continue
        if (x <= 1 or x + w >= width - 1) and w / h < 0.3:   # pionowa krawędź ramki przy brzegu obrazu
            continue
        if blue[y:y + h, x:x + w].mean() / 255 > 0.3:        # pasek UE / naklejka
            continue
        boxes.append(Box(int(x), int(y), int(w), int(h)))

    return boxes


def best_line_group(boxes: list[Box]) -> list[Box]:
    """Największa grupa ramek o podobnej wysokości ułożonych w jednej (być może pochyłej) linii."""
    best = []

    for anchor in boxes:
        similar = [b for b in boxes if 0.75 <= b.h / anchor.h <= 1.33]
        if len(similar) < len(best):
            continue

        # Dopasowanie linii do środków ramek i odrzucenie odstających
        group = similar
        for _ in range(2):
            if len(group) < 2:
                break
            xs = np.array([b.x + b.w / 2 for b in group])
            ys = np.array([b.cy for b in group])
            slope, intercept = np.polyfit(xs, ys, 1) if len(group) > 2 else (0.0, np.median(ys))
            slope = float(np.clip(slope, -0.35, 0.35))
            tolerance = 0.25 * anchor.h
            group = [b for b in similar
                     if abs(b.cy - (slope * (b.x + b.w / 2) + intercept)) <= tolerance]

        if anchor in group and len(group) > len(best):
            best = group

    return sorted(best, key=lambda b: b.x)


def merge_overlapping(boxes: list[Box]) -> list[Box]:
    """Skleja ramki mocno nachodzące na siebie w poziomie (rozbite znaki)."""
    merged = []
    for box in sorted(boxes, key=lambda b: b.x):
        if merged:
            last = merged[-1]
            overlap = min(last.x2, box.x2) - max(last.x, box.x)
            if overlap > 0.5 * min(last.w, box.w):
                merged[-1] = last.union(box)
                continue
        merged.append(box)
    return merged


def split_wide(boxes: list[Box], binary: np.ndarray) -> list[Box]:
    """Rozcina ramki zbyt szerokie względem typowego znaku w minimach projekcji pionowej."""
    if len(boxes) < 3:
        return boxes

    typical_width = np.median([b.w for b in boxes])
    result = []

    for box in boxes:
        parts = round(box.w / typical_width)
        if box.w / box.h < 0.85 or parts < 2:
            result.append(box)
            continue

        column_sums = binary[box.y:box.y2, box.x:box.x2].sum(axis=0)
        cuts = [0]
        for k in range(1, parts):
            center = round(k * box.w / parts)
            lo, hi = max(1, center - box.w // (2 * parts)), min(box.w - 1, center + box.w // (2 * parts))
            cuts.append(lo + int(np.argmin(column_sums[lo:hi])))
        cuts.append(box.w)

        result.extend(Box(box.x + a, box.y, b - a, box.h) for a, b in zip(cuts, cuts[1:]) if b > a)

    return result


# Preferencja liczby znaków (rozkład długości etykiet: najczęściej 6-8)
COUNT_PRIOR = {5: -0.5, 6: 0.0, 7: 0.3, 8: 0.0, 9: -0.7, 10: -2.0}


def group_score(group: list[Box], variant: str) -> float:
    """Ocena grupy bez znajomości etykiety.

    Prawdziwe znaki mają podobną wysokość i szerokość, równe odstępy, a ich górne
    i dolne krawędzie leżą na prostych. Wagi dobrano przeszukiwaniem siatki na zbiorze
    treningowym (kryterium: liczba segmentów równa długości etykiety).
    """
    n = len(group)
    if n < 2:
        return -10.0
    prior = COUNT_PRIOR.get(n, -2.0 * (5 - n) if n < 5 else -4.0)

    heights = np.array([b.h for b in group], dtype=float)
    widths = np.array([b.w for b in group], dtype=float)
    centers = np.array([b.x + b.w / 2 for b in group])

    def line_residual(values):
        coeffs = np.polyfit(centers, values, 1) if n > 2 else [0.0, values.mean()]
        return np.std(values - np.polyval(coeffs, centers)) / heights.mean()

    alignment = line_residual(np.array([b.y for b in group], dtype=float)) \
        + line_residual(np.array([b.y2 for b in group], dtype=float))
    gaps = np.diff(centers)

    return (prior
            - 5 * alignment
            - 2 * gaps.std() / gaps.mean()
            - 4 * heights.std() / heights.mean()
            - 2 * widths.std() / widths.mean()
            + 0.25 * ("_dark" in variant))


def segment_variants(image: np.ndarray) -> list[Segmentation]:
    """Wynik segmentacji dla KAŻDEGO z 16 wariantów binaryzacji, z oceną group_score.

    Używane w etapie 3, gdzie wariant można wybrać także na podstawie pewności CNN.
    """
    gray, blue, scale = preprocess(image)

    results = []
    for name, binary in binarizations(gray).items():
        candidates = find_candidates(binary, blue)
        group = best_line_group(candidates)
        group = split_wide(merge_overlapping(group), binary)
        score = group_score(group, name)

        boxes = [Box(round(b.x / scale), round(b.y / scale),
                     max(1, round(b.w / scale)), max(1, round(b.h / scale))) for b in group]
        results.append(Segmentation(boxes=boxes, binary=binary, scale=scale, variant=name,
                                    candidates=candidates, score=score))

    return results


def segment_plate(image: np.ndarray) -> Segmentation:
    """Zwraca ramki znaków posortowane od lewej do prawej (wariant z najwyższym group_score)."""
    # max() przy remisie zwraca pierwszy element - tak samo jak wcześniejsza pętla z "score > best"
    return max(segment_variants(image), key=lambda s: s.score)


def crop_characters(image: np.ndarray, boxes: list[Box], size: int = 32, margin: float = 0.1,
                    dark_text: bool = True) -> list[np.ndarray]:
    """Wycina znaki jako kwadraty size x size w skali szarości z zachowaniem proporcji.

    Wycinki są ujednolicone: znak zawsze ciemny na jasnym tle (dark_text=False odwraca
    jasne znaki) i kontrast rozciągnięty do pełnego zakresu 0-255.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if not dark_text:
        gray = cv2.bitwise_not(gray)
    crops = []

    for b in boxes:
        pad = round(margin * b.h)
        x1, y1 = max(0, b.x - pad), max(0, b.y - pad)
        x2, y2 = min(gray.shape[1], b.x2 + pad), min(gray.shape[0], b.y2 + pad)
        crop = stretch_contrast(gray[y1:y2, x1:x2])

        # Dopełnienie do kwadratu kolorem brzegu, potem skalowanie
        h, w = crop.shape
        side = max(h, w)
        border = int(np.median(np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])))
        square = np.full((side, side), border, dtype=np.uint8)
        square[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop
        crops.append(cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA))

    return crops


def stretch_contrast(gray: np.ndarray, low: float = 2, high: float = 98) -> np.ndarray:
    """Liniowe rozciągnięcie jasności między percentylami low i high do zakresu 0-255."""
    lo, hi = np.percentile(gray, [low, high])
    if hi - lo < 1:
        return gray.copy()
    return np.clip((gray.astype(np.float32) - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8)
