import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
from pathlib import Path
import torch
from ultralytics import YOLO

def main():
    data_yaml = "dataset/data.yaml"
    output_dir = Path("runs/member2")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO("yolov8s.pt")

    # Train Model B (YOLOv8s) with identical split/seed and batch=8
    model.train(
        data=data_yaml,
        epochs=50,
        batch=8,
        imgsz=640,
        device=device,
        seed=42,
        deterministic=True,
        workers=0,
        patience=15,
        optimizer="AdamW",
        lr0=0.001,
        project=str(output_dir),
        name="model_B_yolov8s",
        exist_ok=True,
        plots=True,
    )

    best_pt = output_dir / "model_B_yolov8s" / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))

    # Evaluate on the exact same test split
    val_results = best_model.val(
        data=data_yaml,
        split="test",
        imgsz=640,
        batch=8,
        device=device,
        project=str(output_dir),
        name="model_B_test",
        exist_ok=True,
        plots=True,
    )

    p = float(val_results.box.mp)
    r = float(val_results.box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    metrics = {
        "model": "YOLOv8s",
        "precision_macro": p,
        "recall_macro": r,
        "f1_from_macro_precision_recall": f1,
        "mAP50": float(val_results.box.map50),
        "mAP50_95": float(val_results.box.map),
        "inference_ms_per_image": float(val_results.speed["inference"]),
        "evaluation_split": "test",
        "evaluation_imgsz": 640,
        "evaluation_batch": 8,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "training_run": str((output_dir / "model_B_yolov8s").resolve()),
    }

    metrics_path = output_dir / "model_B_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
