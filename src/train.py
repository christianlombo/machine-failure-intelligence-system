
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import FEATURES, create_preprocessor


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "raw" / "ai4i2020.csv"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "machine_failure_model.joblib"


def create_model():
    """Create the complete preprocessing and classification pipeline."""

    return Pipeline([
        ("preprocessing", create_preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])


def train():
    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES].copy()
    y = df["Machine failure"].copy()

    # 2. Separate the final test set (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 3. Split training data into training and validation sets
    X_subtrain, X_validation, y_subtrain, y_validation = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=42,
        stratify=y_train
    )

    print("\nDataset split:")
    print(f"Training:   {len(X_subtrain)}")
    print(f"Validation: {len(X_validation)}")
    print(f"Testing:    {len(X_test)}")

    # 4. Train initial model
    model = create_model()
    model.fit(X_subtrain, y_subtrain)

    # 5. Evaluate on validation data
    validation_probabilities = model.predict_proba(X_validation)[:, 1]

    print("\nVALIDATION RESULTS (threshold = 0.50)")
    validation_predictions = (
        validation_probabilities >= 0.50
    ).astype(int)

    print(classification_report(
        y_validation,
        validation_predictions,
        zero_division=0
    ))

    print("Validation confusion matrix:")
    print(confusion_matrix(y_validation, validation_predictions))

    print(
        "Validation PR-AUC:",
        round(
            average_precision_score(
                y_validation,
                validation_probabilities
            ),
            4
        )
    )

    # 6. Examine alternative thresholds using validation data
    print("\nVALIDATION THRESHOLD COMPARISON")

    for threshold in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:
        predictions = (
            validation_probabilities >= threshold
        ).astype(int)

        print(
            f"Threshold: {threshold:.2f} | "
            f"Precision: {precision_score(y_validation, predictions, zero_division=0):.3f} | "
            f"Recall: {recall_score(y_validation, predictions, zero_division=0):.3f} | "
            f"F1: {f1_score(y_validation, predictions, zero_division=0):.3f}"
        )

    # 7. Refit the pipeline using all training data
    final_model = create_model()
    final_model.fit(X_train, y_train)

    # 8. Evaluate final model on the untouched test set
    test_probabilities = final_model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= 0.50).astype(int)

    print("\nFINAL TEST RESULTS (threshold = 0.50)")
    print(classification_report(
        y_test,
        test_predictions,
        zero_division=0
    ))

    print("Test confusion matrix:")
    print(confusion_matrix(y_test, test_predictions))

    print(
        "Test PR-AUC:",
        round(average_precision_score(y_test, test_probabilities), 4)
    )

    # 9. Save the complete pipeline
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(final_model, MODEL_PATH)

    print(f"\nModel successfully saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()
