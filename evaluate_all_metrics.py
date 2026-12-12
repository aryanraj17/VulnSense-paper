
import os
import json
import csv
import time
import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    balanced_accuracy_score
)

from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification
)

from torch_geometric.loader import DataLoader
from core.gnn_scanner import GNNScanner, DEVICE as GNN_DEVICE


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TEST_PATH = "data/processed/test.json"
CODEBERT_PATH = "models/codebert/binary"
RESULT_DIR = "results/metrics"

BATCH_SIZE = 16
TEMPERATURE = 1.5

os.makedirs(RESULT_DIR, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# LOAD TEST DATA
# --------------------------------------------------

print("\nLoading test dataset...")

with open(TEST_PATH, "r", encoding="utf-8") as f:
    test_data = json.load(f)

codes = [item["code"] for item in test_data]
y_true = np.array([int(item["label"]) for item in test_data])

if not set(np.unique(y_true)).issubset({0, 1}):
    raise ValueError("Test dataset must contain binary labels 0 and 1.")

if len(np.unique(y_true)) != 2:
    raise ValueError("ROC-AUC requires both classes in the test dataset.")

print("Total samples:", len(test_data))
print("Safe samples:", int(np.sum(y_true == 0)))
print("Vulnerable samples:", int(np.sum(y_true == 1)))


# --------------------------------------------------
# METRIC CALCULATION
# --------------------------------------------------

def calculate_metrics(name, labels, predictions, probabilities):

    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()

    metrics = {
        "model": name,
        "samples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_weighted": float(
            precision_score(
                labels, predictions,
                average="weighted",
                zero_division=0
            )
        ),
        "recall_weighted": float(
            recall_score(
                labels, predictions,
                average="weighted",
                zero_division=0
            )
        ),
        "f1_weighted": float(
            f1_score(
                labels, predictions,
                average="weighted",
                zero_division=0
            )
        ),
        "precision_binary": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall_binary": float(
            recall_score(labels, predictions, zero_division=0)
        ),
        "f1_binary": float(
            f1_score(labels, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(labels, probabilities)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        }
    }

    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nClassification Report:")
    print(
        classification_report(
            labels,
            predictions,
            target_names=["Safe", "Vulnerable"],
            zero_division=0
        )
    )

    return metrics


# --------------------------------------------------
# GRAPHCODEBERT EVALUATION
# --------------------------------------------------

print("\nLoading GraphCodeBERT...")
start = time.time()

tokenizer = RobertaTokenizer.from_pretrained(CODEBERT_PATH)

codebert = RobertaForSequenceClassification.from_pretrained(
    CODEBERT_PATH
)

codebert.to(DEVICE)
codebert.eval()

print("GraphCodeBERT loaded on:", DEVICE)

codebert_probs = []

print("\nEvaluating GraphCodeBERT...")

with torch.inference_mode():

    for start_idx in range(0, len(codes), BATCH_SIZE):

        batch_codes = codes[start_idx:start_idx + BATCH_SIZE]

        inputs = tokenizer(
            batch_codes,
            max_length=512,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        outputs = codebert(**inputs)

        # Same temperature scaling used by the
        # project's existing CodeBERT evaluation.
        probabilities = torch.softmax(
            outputs.logits / TEMPERATURE,
            dim=1
        )[:, 1]

        codebert_probs.extend(
            probabilities.cpu().numpy().tolist()
        )

codebert_probs = np.array(codebert_probs)

codebert_preds = (codebert_probs >= 0.5).astype(int)

codebert_metrics = calculate_metrics(
    "GraphCodeBERT",
    y_true,
    codebert_preds,
    codebert_probs
)

print(
    "GraphCodeBERT evaluation time:",
    round(time.time() - start, 2),
    "seconds"
)


# --------------------------------------------------
# GRAPHSAGE EVALUATION
# --------------------------------------------------

print("\nLoading GraphSAGE...")
start = time.time()

gnn = GNNScanner()

if gnn.model is None:
    raise RuntimeError(
        "GraphSAGE model did not load. "
        "Check models/gnn/gnn_model.pt"
    )

gnn.model.eval()

print("GraphSAGE loaded on:", GNN_DEVICE)

print("\nConverting complete test dataset into graphs...")

graphs = []

for index, item in enumerate(test_data):

    graph = gnn.builder.code_to_graph(
        item["code"],
        label=int(item["label"]),
        lang="c"
    )

    if graph is None:
        raise RuntimeError(
            f"Graph creation failed at sample {index}"
        )

    graphs.append(graph)

    if (index + 1) % 250 == 0:
        print(f"Processed {index + 1}/{len(test_data)} graphs")

print("Total graphs:", len(graphs))

gnn_loader = DataLoader(
    graphs,
    batch_size=32,
    shuffle=False
)

gnn_probs = []

print("\nEvaluating GraphSAGE...")

with torch.inference_mode():

    for batch in gnn_loader:

        batch = batch.to(GNN_DEVICE)

        logits = gnn.model(
            batch.x,
            batch.edge_index,
            batch.batch
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )[:, 1]

        gnn_probs.extend(
            probabilities.cpu().numpy().tolist()
        )

gnn_probs = np.array(gnn_probs)

gnn_preds = (gnn_probs >= 0.5).astype(int)

gnn_metrics = calculate_metrics(
    "GraphSAGE",
    y_true,
    gnn_preds,
    gnn_probs
)

print(
    "GraphSAGE evaluation time:",
    round(time.time() - start, 2),
    "seconds"
)


# --------------------------------------------------
# SAVE METRICS
# --------------------------------------------------

all_metrics = {
    "evaluation": {
        "dataset": TEST_PATH,
        "total_samples": int(len(y_true)),
        "safe_samples": int(np.sum(y_true == 0)),
        "vulnerable_samples": int(np.sum(y_true == 1)),
        "device_codebert": str(DEVICE),
        "device_gnn": str(GNN_DEVICE),
        "codebert_temperature": TEMPERATURE,
        "averaging_method": "weighted",
        "classification_threshold": 0.5
    },
    "models": {
        "GraphCodeBERT": codebert_metrics,
        "GraphSAGE": gnn_metrics
    }
}

metrics_path = os.path.join(
    RESULT_DIR,
    "complete_model_metrics.json"
)

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(all_metrics, f, indent=4)


# --------------------------------------------------
# SAVE INDIVIDUAL PREDICTIONS
# --------------------------------------------------

predictions_path = os.path.join(
    RESULT_DIR,
    "model_predictions.csv"
)

with open(
    predictions_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "sample_id",
        "actual_label",
        "codebert_probability",
        "codebert_prediction",
        "gnn_probability",
        "gnn_prediction"
    ])

    for i in range(len(y_true)):

        writer.writerow([
            i,
            int(y_true[i]),
            float(codebert_probs[i]),
            int(codebert_preds[i]),
            float(gnn_probs[i]),
            int(gnn_preds[i])
        ])


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("EVALUATION COMPLETED")
print("=" * 60)

print("\nSaved files:")
print(metrics_path)
print(predictions_path)

print("\nAll metrics calculated using the same complete test split.")
