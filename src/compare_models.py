import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def main():
    m1_path = Path("runs/member1/model_A_metrics.json")
    m2_path = Path("runs/member2/model_B_metrics.json")
    out_dir = Path("runs/member2")
    out_dir.mkdir(parents=True, exist_ok=True)

    m1 = json.loads(m1_path.read_text())
    m2 = json.loads(m2_path.read_text())

    rows = [
        {
            "Model": m1["model"],
            "Precision": round(m1["precision_macro"], 4),
            "Recall": round(m1["recall_macro"], 4),
            "F1-Score": round(m1["f1_from_macro_precision_recall"], 4),
            "mAP@50": round(m1["mAP50"], 4),
            "mAP@50-95": round(m1["mAP50_95"], 4),
            "Inference (ms/img)": round(m1["inference_ms_per_image"], 2),
        },
        {
            "Model": m2["model"],
            "Precision": round(m2["precision_macro"], 4),
            "Recall": round(m2["recall_macro"], 4),
            "F1-Score": round(m2["f1_from_macro_precision_recall"], 4),
            "mAP@50": round(m2["mAP50"], 4),
            "mAP@50-95": round(m2["mAP50_95"], 4),
            "Inference (ms/img)": round(m2["inference_ms_per_image"], 2),
        },
    ]

    df = pd.DataFrame(rows)
    csv_path = out_dir / "comparison_table.csv"
    df.to_csv(csv_path, index=False)
    print(df.to_string(index=False))

    # Plot side-by-side accuracy metrics
    metrics = ["Precision", "Recall", "F1-Score", "mAP@50", "mAP@50-95"]
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width / 2, [rows[0][k] for k in metrics], width, label="Model A (YOLOv8n)", color="#4C72B0")
    bars2 = ax.bar(x + width / 2, [rows[1][k] for k in metrics], width, label="Model B (YOLOv8s)", color="#55A868")

    ax.set_ylabel("Score")
    ax.set_title("Model Comparison on Test Set (288 Images): YOLOv8n vs YOLOv8s")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, max(max(rows[0][k], rows[1][k]) for k in metrics) + 0.1)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    chart_path = out_dir / "model_comparison.png"
    fig.savefig(chart_path, dpi=200)
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {chart_path}")

if __name__ == "__main__":
    main()
