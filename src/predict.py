from pathlib import Path
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "machine_failure_model.joblib"

_model = None


def load_model():
    global _model

    if _model is None:
        _model = joblib.load(MODEL_PATH)

    return _model


def predict_failure(machine_data: dict, threshold: float = 0.5):
    model = load_model()

    input_df = pd.DataFrame([machine_data])

    probability = float(model.predict_proba(input_df)[0][1])
    prediction = int(probability >= threshold)

    return {
        "failure_prediction": prediction,
        "failure_probability": round(probability, 4),
        "risk_level": (
            "HIGH" if prediction == 1 else "LOW"
        ),
        "threshold_used": threshold
    }