"""Train Model A (YOLOv8n) and evaluate on the fixed held-out test set."""
import argparse
import json
import platform
import shutil
from pathlib import Path
import torch
import ultralytics
from ultralytics import YOLO

def train_baseline(data, output, epochs=50, batch=16, imgsz=640):
    data=Path(data).resolve()
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    device=0 if torch.cuda.is_available() else "cpu"
    if device=="cpu":
        raise RuntimeError("GPU not detected. In Colab, select a GPU runtime before training.")
    # Same split and augmentation should be used for Model B unless deliberately studied.
    model=YOLO("yolov8n.pt")
    model.train(data=str(data), epochs=epochs, batch=batch, imgsz=imgsz,
                device=device, seed=42, deterministic=True, workers=2,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.25, fliplr=0.5, flipud=0.0,
                mosaic=0.0, mixup=0.0, degrees=0.0, translate=0.0, scale=0.0,
                patience=15, optimizer="AdamW", lr0=0.001,
                project=str(output), name="model_A_yolov8n", exist_ok=False, plots=True)
    run_dir=Path(model.trainer.save_dir)
    best=run_dir/"weights/best.pt"
    # Do not tune settings on this test split; use validation during model selection.
    metrics=YOLO(str(best)).val(data=str(data), split="test", imgsz=640,
                                batch=16, device=device, plots=True,
                                project=str(output), name="model_A_test", exist_ok=False)
    p,r=float(metrics.box.mp),float(metrics.box.mr)
    result={"model":"YOLOv8n","precision_macro":p,"recall_macro":r,
            "f1_from_macro_precision_recall":2*p*r/(p+r) if p+r else 0.0,
            "mAP50":float(metrics.box.map50),"mAP50_95":float(metrics.box.map),
            "inference_ms_per_image":float(metrics.speed["inference"]),
            "evaluation_split":"test","evaluation_imgsz":640,"evaluation_batch":16,
            "gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,
            "ultralytics":ultralytics.__version__,"python":platform.python_version(),
            "training_run":str(run_dir)}
    (output/"model_A_metrics.json").write_text(json.dumps(result,indent=2))
    shutil.copy2(best,output/"baseline_best.pt")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="dataset/data.yaml")
    p.add_argument("--output",default="runs/member1");p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--batch",type=int,default=16);p.add_argument("--imgsz",type=int,default=640)
    a=p.parse_args();print(json.dumps(train_baseline(a.data,a.output,a.epochs,a.batch,a.imgsz),indent=2))
