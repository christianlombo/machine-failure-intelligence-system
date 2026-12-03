from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from src.preprocessing import FEATURES


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "machine_failure_model.joblib"
DATA_PATH = ROOT_DIR / "data" / "raw" / "ai4i2020.csv"
OUTPUT_DIR = ROOT_DIR / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load the trained model and dataset
# --------------------------------------------------

def load_resources():
    pipeline = joblib.load(MODEL_PATH)
    data = pd.read_csv(DATA_PATH)

    X = data[FEATURES]

    return pipeline, data, X


# --------------------------------------------------
# 3. Prepare data for SHAP
# --------------------------------------------------

def prepare_explainer(pipeline):
    preprocessor = pipeline.named_steps["preprocessing"]
    classifier = pipeline.named_steps["model"]

    explainer = shap.TreeExplainer(classifier)

    feature_names = preprocessor.get_feature_names_out()

    return preprocessor, explainer, feature_names


# --------------------------------------------------
# 4. Handle SHAP output for binary classification
# --------------------------------------------------

def get_failure_shap_values(explainer, transformed_data):
    shap_values = explainer.shap_values(transformed_data)

    if isinstance(shap_values, list):
        values = shap_values[1]
    elif shap_values.ndim == 3:
        values = shap_values[:, :, 1]
    else:
        values = shap_values

    expected_value = explainer.expected_value

    if isinstance(expected_value, (list, np.ndarray)):
        base_value = float(np.asarray(expected_value).flatten()[1])
    else:
        base_value = float(expected_value)

    return values, base_value


# --------------------------------------------------
# 5. Global feature importance
# --------------------------------------------------

def generate_global_explanation(
    preprocessor,
    explainer,
    feature_names,
    X
):
    # Use a representative sample of 500 machines
    sample = X.sample(
        n=min(500, len(X)),
        random_state=42
    )

    transformed = preprocessor.transform(sample)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    values, base_value = get_failure_shap_values(
        explainer,
        transformed
    )

    explanation = shap.Explanation(
        values=values,
        base_values=np.full(len(sample), base_value),
        data=transformed,
        feature_names=feature_names
    )

    # Global feature importance
    plt.figure()
    shap.plots.bar(explanation, max_display=10, show=False)

    plt.title("Global Machine Failure Feature Importance")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "global_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # SHAP beeswarm summary
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=10, show=False)

    plt.title("SHAP Feature Impact on Failure Predictions")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Global explanations generated successfully.")


# --------------------------------------------------
# 6. Individual machine explanation
# --------------------------------------------------

def generate_individual_explanation(
    pipeline,
    preprocessor,
    explainer,
    feature_names,
    data,
    X
):
    # Select an actual machine failure from the dataset
    failure_rows = data[data["Machine failure"] == 1]

    if failure_rows.empty:
        raise ValueError("No machine failure records found.")

    machine = failure_rows.iloc[[0]]
    machine_features = machine[FEATURES]

    transformed = preprocessor.transform(machine_features)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    values, base_value = get_failure_shap_values(
        explainer,
        transformed
    )

    explanation = shap.Explanation(
        values=values[0],
        base_values=base_value,
        data=transformed[0],
        feature_names=feature_names
    )

    probability = pipeline.predict_proba(machine_features)[0][1]

    print("\nIndividual Machine Explanation")
    print("--------------------------------")
    print(f"Actual failure status: {int(machine['Machine failure'].iloc[0])}")
    print(f"Predicted failure probability: {probability:.4f}")
    print(f"Predicted failure risk: {'HIGH' if probability >= 0.5 else 'LOW'}")

    plt.figure()

    shap.plots.waterfall(
        explanation,
        max_display=10,
        show=False
    )

    plt.title("Individual Machine Failure Explanation")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "individual_failure_explanation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nIndividual explanation generated successfully.")


# --------------------------------------------------
# 7. Main execution
# --------------------------------------------------

def main():
    print("Loading model and dataset...")

    pipeline, data, X = load_resources()

    preprocessor, explainer, feature_names = prepare_explainer(
        pipeline
    )

    print("Generating global explanations...")

    generate_global_explanation(
        preprocessor,
        explainer,
        feature_names,
        X
    )

    print("Generating individual explanation...")

    generate_individual_explanation(
        pipeline,
        preprocessor,
        explainer,
        feature_names,
        data,
        X
    )

    print("\nAll SHAP explanations completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()