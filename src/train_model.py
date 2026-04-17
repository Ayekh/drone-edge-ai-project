from __future__ import annotations

import time
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import DATASET_PATH, FEATURE_COLUMNS, MODEL_PATH, MODEL_DIR, RANDOM_STATE


def build_models() -> dict[str, Pipeline]:
    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), FEATURE_COLUMNS)],
        remainder="drop",
    )

    return {
        "logistic_regression": Pipeline([
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1500, random_state=RANDOM_STATE)),
        ]),
        "random_forest": Pipeline([
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_split=4,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
    }


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLUMNS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    models = build_models()
    best_name = None
    best_model = None
    best_f1 = -1.0

    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - start

        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="weighted")

        print(f"\n=== {name} ===")
        print(f"Training time: {train_time:.4f}s")
        print(f"Accuracy: {acc:.4f}")
        print(f"Weighted F1: {f1:.4f}")
        print(classification_report(y_test, preds))

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_model = model

    assert best_model is not None
    joblib.dump(best_model, MODEL_PATH)
    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
