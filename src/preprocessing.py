from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUMERICAL_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

CATEGORICAL_FEATURES = ["Type"]

FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

def create_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("nums", StandardScaler(), NUMERICAL_FEATURES),
            ("cats", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)
        ]
    )