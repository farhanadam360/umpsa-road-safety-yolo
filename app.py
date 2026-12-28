from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from src.utils import assess, detect, load_model

MODEL_PATH = Path(__file__).parent / "models" / "best.pt"
COLORS = {"pothole": "#d7263d", "crack": "#f49d37", "manhole": "#1b6ca8"}
ADVICE = {
    "High": "Report to campus maintenance for urgent inspection.",
    "Moderate": "Schedule an inspection.",
    "Low": "Monitor during routine checks.",
    "None detected": "The model found no potholes or cracks. Check the photo yourself too.",
}

st.set_page_config(page_title="UMPSA road damage detection", layout="wide")
st.title("UMPSA road damage detection")
st.write("Upload road photos to find potholes, cracks and manholes and get a risk level.")


@st.cache_resource
def get_model():
    return load_model(str(MODEL_PATH))


def draw(image, detections):
    out = image.copy()
    pen = ImageDraw.Draw(out)
    width = max(2, out.width // 300)
    for d in detections:
        color = COLORS.get(d["label"].lower(), "#555555")
        x1, y1, x2, y2 = d["box"]
        pen.rectangle((x1, y1, x2, y2), outline=color, width=width)
        pen.text((x1 + 4, max(0, y1 - 14)), f'{d["label"]} {d["conf"]:.2f}', fill=color)
    return out


has_model = MODEL_PATH.exists()
if not has_model:
    st.warning("Test mode: models/best.pt is missing, so the boxes are fixed sample data. "
               "Do not use these screenshots in the report.")

conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
files = st.file_uploader("Road photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
if not files:
    st.info("Add one or more photos to start.")

summary = []
for f in files or []:
    image = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    w, h = image.size
    if has_model:
        detections, ms = detect(get_model(), image, conf)
    else:
        detections = [
            {"label": "pothole", "conf": 0.80, "box": (w * .30, h * .55, w * .50, h * .70)},
            {"label": "crack", "conf": 0.60, "box": (w * .55, h * .60, w * .85, h * .68)},
        ]
        ms = None
    report = assess(detections, w, h)

    st.subheader(f.name)
    left, right = st.columns([3, 1])
    left.image(draw(image, detections), use_container_width=True)
    right.metric("Risk level", report["level"])
    right.write(ADVICE[report["level"]])
    for label in ("pothole", "crack", "manhole"):
        right.write(f"{label.title()}s: {report['counts'].get(label, 0)}")
    if ms is not None:
        right.caption(f"Inference time: {ms:.0f} ms")

    summary.append({"image": f.name, **{k: report["counts"].get(k, 0) for k in COLORS},
                    "score": report["score"], "risk": report["level"]})

if summary:
    table = pd.DataFrame(summary)
    st.subheader("Summary")
    st.dataframe(table, hide_index=True)
    st.download_button("Download CSV", table.to_csv(index=False), "road_report.csv", "text/csv")
