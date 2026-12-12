
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

# File paths
CSV_PATH = "results/metrics/model_predictions.csv"
OUTPUT_DIR = "results/metrics"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load existing predictions
df = pd.read_csv(CSV_PATH)

y_true = df["actual_label"]

models = {
    "GraphCodeBERT": "codebert_probability",
    "GraphSAGE": "gnn_probability"
}

for model_name, probability_column in models.items():

    y_scores = df[probability_column]

    # ---------------- ROC CURVE ----------------
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = roc_auc_score(y_true, y_scores)

    plt.figure(figsize=(8, 6))
    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model_name} (AUC = {roc_auc:.4f})"
    )
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{model_name} - ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    roc_filename = (
        "graphcodebert_roc_curve.png"
        if model_name == "GraphCodeBERT"
        else "graphsage_roc_curve.png"
    )

    plt.savefig(
        os.path.join(OUTPUT_DIR, roc_filename),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # ---------------- PRECISION-RECALL CURVE ----------------
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    avg_precision = average_precision_score(y_true, y_scores)

    plt.figure(figsize=(8, 6))
    plt.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{model_name} (AP = {avg_precision:.4f})"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{model_name} - Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    pr_filename = (
        "graphcodebert_precision_recall_curve.png"
        if model_name == "GraphCodeBERT"
        else "graphsage_precision_recall_curve.png"
    )

    plt.savefig(
        os.path.join(OUTPUT_DIR, pr_filename),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print(f"\n{model_name}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Average Precision: {avg_precision:.4f}")

print("\nAll four individual plots generated successfully!")
print(f"Saved in: {OUTPUT_DIR}")
