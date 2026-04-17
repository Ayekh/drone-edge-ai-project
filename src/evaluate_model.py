from __future__ import annotations

import time
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split

from config import (
    DATASET_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    METRICS_PATH,
    CONFUSION_MATRIX_PATH,
    CLASS_NAMES,
    MODEL_DIR,
    RANDOM_STATE,
)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLUMNS]
    y = df["label"]

    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    model = joblib.load(MODEL_PATH)

    start = time.perf_counter()
    preds = model.predict(X_test)
    end = time.perf_counter()

    total_time = end - start
    avg_inference_ms = (total_time / len(X_test)) * 1000

    acc = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, average="weighted")
    recall = recall_score(y_test, preds, average="weighted")
    f1 = f1_score(y_test, preds, average="weighted")
    report = classification_report(y_test, preds)

    metrics_text = f"""Evaluation Summary
===================
Accuracy: {acc:.4f}
Precision (weighted): {precision:.4f}
Recall (weighted): {recall:.4f}
F1-score (weighted): {f1:.4f}
Average inference time per sample: {avg_inference_ms:.6f} ms

Classification report:
{report}
"""

    METRICS_PATH.write_text(metrics_text, encoding="utf-8")
    print(metrics_text)
    print(f"Saved metrics to: {METRICS_PATH}")

    cm = confusion_matrix(y_test, preds, labels=CLASS_NAMES)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=200)
    plt.close(fig)
    print(f"Saved confusion matrix to: {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()
