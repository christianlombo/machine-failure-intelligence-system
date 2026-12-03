from src.preprocessing import create_preprocessor

def test_preprocessor_created():
    preprocessor = create_preprocessor()
    assert preprocessor is not None

def test_preprocessor_transforms_expected_columns():
    import pandas as pd

    sample = pd.DataFrame([
        {
        "Type": "L",
            "Air temperature [K]": 300.0,
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 100
        },
        {
            "Type": "H",
            "Air temperature [K]": 301.0,
            "Process temperature [K]": 311.0,
            "Rotational speed [rpm]": 1600,
            "Torque [Nm]": 45.0,
            "Tool wear [min]": 120
        },
        {
            "Type": "M",
            "Air temperature [K]": 302.0,
            "Process temperature [K]": 312.0,
            "Rotational speed [rpm]": 1700,
            "Torque [Nm]": 50.0,
            "Tool wear [min]": 150
        }
    ])

    preprocessor = create_preprocessor()
    transformed = preprocessor.fit_transform(sample)

    assert transformed.shape == (3,8)