"""Model loading, defect counting and road risk rating from YOLO detections.

Each detection is a dict: {"label": str, "conf": float, "box": (x1, y1, x2, y2)}.
The thresholds are our own project assumptions, not a road engineering standard.
"""
from collections import Counter

WEIGHTS = {"pothole": 3.0, "crack": 1.0, "manhole": 0.0}  # a covered manhole is not damage
MODERATE_SCORE = 3.0
HIGH_SCORE = 9.0
LARGE_POTHOLE_AREA = 0.05  # share of the image covered by one pothole box


def area_ratio(box, width, height):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1) / (width * height)


def assess(detections, width, height):
    counts = Counter(d["label"].lower() for d in detections)
    score = 0.0
    large_pothole = False
    for d in detections:
        label = d["label"].lower()
        ratio = area_ratio(d["box"], width, height)
        # Bigger boxes add more: up to double the base weight at 10% of the image.
        score += WEIGHTS.get(label, 0.0) * (1 + min(ratio / 0.10, 1))
        if label == "pothole" and ratio >= LARGE_POTHOLE_AREA:
            large_pothole = True

    if score >= HIGH_SCORE or large_pothole:
        level = "High"
    elif score >= MODERATE_SCORE:
        level = "Moderate"
    elif score > 0:
        level = "Low"
    else:
        level = "None detected"
    return {"counts": dict(counts), "score": round(score, 2), "level": level}



def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


def detect(model, image, conf=0.25):
    result = model.predict(image, conf=conf, verbose=False)[0]
    detections = [
        {"label": result.names[int(b.cls)], "conf": float(b.conf), "box": tuple(b.xyxy[0].tolist())}
        for b in result.boxes
    ]
    return detections, result.speed["inference"]
