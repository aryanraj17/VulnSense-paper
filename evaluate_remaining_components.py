
"""
Evaluate YARA, AST, and the complete VulnSense ensemble.

Uses:
- Existing GraphCodeBERT and GraphSAGE probabilities from CSV
- Existing test dataset
- Actual YARA and AST scoring logic from core/ensemble.py

Does NOT retrain or rerun either deep-learning model.
"""

import os
import sys
import json
import csv

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
)

from core.yara_scanner import compile_rules, scan_code
from core.ast_parser import ASTParser


# ============================================================
# CONFIGURATION
# ============================================================

TEST_PATH = "data/processed/test.json"
PREDICTIONS_PATH = "results/metrics/model_predictions.csv"
RULES_PATH = "rules/custom"
OUTPUT_PATH = "results/metrics/remaining_components_metrics.json"

THRESHOLD = 0.50
CODEBERT_TEMPERATURE = 1.5

WEIGHTS = {
    "codebert": 0.50,
    "gnn": 0.25,
    "yara": 0.15,
    "ast": 0.10,
}

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)


# ============================================================
# LOAD DATA AND EXISTING MODEL PREDICTIONS
# ============================================================

print("\nLoading test dataset...")

with open(TEST_PATH, "r", encoding="utf-8") as f:
    test_data = json.load(f)

codes = [item["code"] for item in test_data]
y_true = np.array([int(item["label"]) for item in test_data])

languages = [
    item.get("lang", "c")
    for item in test_data
]

if not set(np.unique(y_true)).issubset({0, 1}):
    raise ValueError("Test labels must be binary: 0 and 1.")

if len(np.unique(y_true)) != 2:
    raise ValueError("Both classes are required for ROC-AUC.")

print("Test samples:", len(y_true))
print("Safe:", int(np.sum(y_true == 0)))
print("Vulnerable:", int(np.sum(y_true == 1)))


print("\nLoading existing model predictions...")

codebert_probs = []
gnn_probs = []
csv_labels = []
sample_ids = []

with open(PREDICTIONS_PATH, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)

    for row in reader:
        sample_ids.append(int(row["sample_id"]))
        csv_labels.append(int(row["actual_label"]))
        codebert_probs.append(float(row["codebert_probability"]))
        gnn_probs.append(float(row["gnn_probability"]))

codebert_probs = np.asarray(codebert_probs, dtype=float)
gnn_probs = np.asarray(gnn_probs, dtype=float)
csv_labels = np.asarray(csv_labels, dtype=int)
sample_ids = np.asarray(sample_ids, dtype=int)

if len(codebert_probs) != len(y_true):
    raise ValueError(
        "CSV and test dataset have different sample counts."
    )

if not np.array_equal(sample_ids, np.arange(len(y_true))):
    raise ValueError(
        "CSV sample IDs are not in the expected original order."
    )

if not np.array_equal(csv_labels, y_true):
    raise ValueError(
        "CSV labels do not match test.json. "
        "Do not evaluate mismatched predictions."
    )

if not (
    np.all(np.isfinite(codebert_probs))
    and np.all(np.isfinite(gnn_probs))
):
    raise ValueError("Non-finite probabilities found in CSV.")

if not (
    np.all((codebert_probs >= 0) & (codebert_probs <= 1))
    and np.all((gnn_probs >= 0) & (gnn_probs <= 1))
):
    raise ValueError("CSV probabilities must be between 0 and 1.")

print("Existing predictions loaded and sample alignment verified.")


# ============================================================
# REPRODUCE CODEBERT CALIBRATION FROM ensemble.py
# ============================================================

def recover_raw_codebert_probability(temp_probability, temperature):
    """
    evaluate_all_metrics.py stores:
        sigmoid(logit / temperature)

    ensemble.py uses unscaled softmax probabilities.

    Recover the unscaled binary probability from the stored
    temperature-scaled probability.
    """

    p = np.clip(temp_probability, 1e-7, 1 - 1e-7)

    logit = np.log(p / (1 - p))

    raw_logit = temperature * logit

    return 1.0 / (1.0 + np.exp(-raw_logit))


def calibrate_codebert_probability(raw_probability):
    """Exact calibration thresholds from CodeBERTScanner."""

    if raw_probability >= 0.95:
        return 0.90

    if raw_probability >= 0.80:
        return 0.75

    if raw_probability >= 0.60:
        return 0.55

    if raw_probability >= 0.40:
        return 0.35

    return raw_probability


raw_codebert_probs = np.array([
    recover_raw_codebert_probability(
        p, CODEBERT_TEMPERATURE
    )
    for p in codebert_probs
])

ensemble_codebert_probs = np.array([
    calibrate_codebert_probability(p)
    for p in raw_codebert_probs
])


# ============================================================
# REPRODUCE YARA SCORING FROM ensemble.py
# ============================================================

def yara_to_score(matches):
    """Same scoring logic as EnsembleScanner._yara_to_score()."""

    if not matches:
        return 0.0

    severity_scores = {
        "CRITICAL": 1.0,
        "HIGH": 0.8,
        "MEDIUM": 0.5,
        "LOW": 0.3,
    }

    scores = [
        severity_scores.get(m["severity"], 0.3)
        for m in matches
    ]

    base = max(scores)
    bonus = min(len(matches) * 0.05, 0.20)

    return min(base + bonus, 1.0)


def yara_override(matches):
    """Same additional YARA verdict override as ensemble.py."""

    high = [
        m for m in matches
        if m["severity"] in ("CRITICAL", "HIGH")
    ]

    medium = [
        m for m in matches
        if m["severity"] == "MEDIUM"
    ]

    format_string = [
        m for m in matches
        if "FormatString" in m["rule"]
    ]

    return (
        len(high) >= 2
        or len(medium) >= 3
        or (len(high) >= 1 and len(medium) >= 1)
        or len(format_string) >= 1
    )


# ============================================================
# REPRODUCE AST SCORING FROM ensemble.py
# ============================================================

def ast_to_score(features):
    """Same scoring logic as EnsembleScanner._ast_to_score()."""

    if not features:
        return 0.0

    score = 0.0

    n_dangerous = len(features.get("dangerous_calls", []))
    score += min(n_dangerous * 0.15, 0.60)

    cyclomatic = features.get("cyclomatic", 1)

    if cyclomatic > 10:
        score += 0.20
    elif cyclomatic > 5:
        score += 0.10

    if features.get("has_pointer") and features.get("has_malloc"):
        score += 0.10

    if features.get("has_malloc") and features.get("has_free"):
        score += 0.10

    return min(score, 1.0)


# ============================================================
# INITIALIZE YARA AND AST
# ============================================================

print("\nCompiling custom YARA rules...")

yara_rules = compile_rules(RULES_PATH)

if yara_rules is None:
    raise RuntimeError(
        "No YARA rules were compiled. Check rules/custom."
    )

print("\nInitializing AST parser...")

ast_parser = ASTParser()


# ============================================================
# EVALUATE YARA AND AST
# ============================================================

yara_scores = []
ast_scores = []
all_yara_matches = []

print("\nEvaluating YARA and AST on the test dataset...")

for i, code in enumerate(codes):

    # YARA
    matches = scan_code(code, yara_rules)

    y_score = yara_to_score(matches)

    yara_scores.append(y_score)
    all_yara_matches.append(matches)

    # AST
    features = ast_parser.extract_features(
        code,
        languages[i]
    )

    a_score = ast_to_score(features)

    ast_scores.append(a_score)

    if (i + 1) % 250 == 0 or i + 1 == len(codes):
        print(f"Processed {i + 1}/{len(codes)} samples")


yara_scores = np.asarray(yara_scores, dtype=float)
ast_scores = np.asarray(ast_scores, dtype=float)

print("\nYARA and AST evaluation completed.")


# ============================================================
# CREATE STANDALONE PREDICTIONS
# ============================================================

yara_preds = (yara_scores > THRESHOLD).astype(int)
ast_preds = (ast_scores > THRESHOLD).astype(int)


# ============================================================
# CALCULATE FULL ENSEMBLE SCORE
# ============================================================

print("\nCalculating VulnSense ensemble scores...")

ensemble_scores = (
    ensemble_codebert_probs * WEIGHTS["codebert"]
    + gnn_probs * WEIGHTS["gnn"]
    + yara_scores * WEIGHTS["yara"]
    + ast_scores * WEIGHTS["ast"]
)

ensemble_preds = (
    ensemble_scores > THRESHOLD
).astype(int)

# Apply the exact YARA override used by EnsembleScanner.
yara_overrides = np.array([
    yara_override(matches)
    for matches in all_yara_matches
])

ensemble_preds = np.where(
    yara_overrides,
    1,
    ensemble_preds
).astype(int)


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(name, labels, predictions, scores):

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "model": name,
        "samples": int(len(labels)),

        "accuracy": float(
            accuracy_score(labels, predictions)
        ),

        "precision_binary": float(
            precision_score(
                labels, predictions,
                zero_division=0
            )
        ),

        "recall_binary": float(
            recall_score(
                labels, predictions,
                zero_division=0
            )
        ),

        "f1_binary": float(
            f1_score(
                labels, predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(labels, scores)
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


# ============================================================
# GENERATE RESULTS
# ============================================================

print("\nCalculating final metrics...")

yara_metrics = calculate_metrics(
    "Custom YARA Rules",
    y_true,
    yara_preds,
    yara_scores
)

ast_metrics = calculate_metrics(
    "AST Heuristics",
    y_true,
    ast_preds,
    ast_scores
)

ensemble_metrics = calculate_metrics(
    "VulnSense Ensemble",
    y_true,
    ensemble_preds,
    ensemble_scores
)


# ============================================================
# SAVE JSON REPORT
# ============================================================

report = {
    "evaluation": {
        "dataset": TEST_PATH,
        "total_samples": int(len(y_true)),
        "safe_samples": int(np.sum(y_true == 0)),
        "vulnerable_samples": int(np.sum(y_true == 1)),
        "threshold": THRESHOLD,
        "codebert_temperature": CODEBERT_TEMPERATURE,
        "codebert_probability_recovery": (
            "Inverse temperature scaling followed by "
            "CodeBERTScanner calibration"
        ),
        "gnn_probabilities_source": PREDICTIONS_PATH,
        "model_retraining": False,
        "weights": WEIGHTS,
        "ensemble_yara_override_enabled": True
    },

    "models": {
        "YARA": yara_metrics,
        "AST": ast_metrics,
        "VulnSense_Ensemble": ensemble_metrics
    }
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)


# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("VULNSENSE ADDITIONAL COMPONENT EVALUATION")
print("=" * 65)

for name, metrics in report["models"].items():

    print(f"\n{name}")
    print("-" * 45)

    print(f"Accuracy : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {metrics['precision_binary'] * 100:.2f}%")
    print(f"Recall   : {metrics['recall_binary'] * 100:.2f}%")
    print(f"F1-Score : {metrics['f1_binary'] * 100:.2f}%")
    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")

    print("Confusion Matrix:", metrics["confusion_matrix"])

print("\n" + "=" * 65)
print("EVALUATION COMPLETED")
print("=" * 65)
print("Report saved to:", OUTPUT_PATH)
