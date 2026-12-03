from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp

from src.preprocessing import FEATURES, NUMERICAL_FEATURES


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "raw" / "ai4i2020.csv"

OUTPUT_DIR = ROOT_DIR / "reports" / "monitoring"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load reference data
# --------------------------------------------------

def load_reference_data():

    data = pd.read_csv(DATA_PATH)

    return data[FEATURES].copy()


# --------------------------------------------------
# 3. Simulate incoming machine data
# --------------------------------------------------

def simulate_current_data(reference_data):

    current_data = reference_data.sample(
        n=min(1000, len(reference_data)),
        random_state=21
    ).copy()

    # Simulate changed operating conditions
    current_data["Air temperature [K]"] += 5

    current_data["Rotational speed [rpm]"] *= 1.10

    return current_data


# --------------------------------------------------
# 4. Calculate Population Stability Index
# --------------------------------------------------

def calculate_psi(reference, current, bins=10):

    reference = np.asarray(reference)
    current = np.asarray(current)

    breakpoints = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if len(breakpoints) < 3:
        return 0.0

    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    reference_counts, _ = np.histogram(
        reference,
        bins=breakpoints
    )

    current_counts, _ = np.histogram(
        current,
        bins=breakpoints
    )

    reference_percentages = (
        reference_counts + 0.001
    ) / (len(reference) + 0.001 * bins)

    current_percentages = (
        current_counts + 0.001
    ) / (len(current) + 0.001 * bins)

    psi = np.sum(
        (current_percentages - reference_percentages)
        * np.log(current_percentages / reference_percentages)
    )

    return float(psi)


# --------------------------------------------------
# 5. Detect numerical drift
# --------------------------------------------------

def detect_numerical_drift(reference_data, current_data):

    results = []

    for feature in NUMERICAL_FEATURES:

        reference = reference_data[feature]
        current = current_data[feature]

        statistic, p_value = ks_2samp(
            reference,
            current
        )

        psi = calculate_psi(reference, current)

        results.append({
            "feature": feature,
            "reference_mean": reference.mean(),
            "current_mean": current.mean(),
            "ks_statistic": statistic,
            "p_value": p_value,
            "psi": psi,
            "drift_detected": bool(
                p_value < 0.05 or psi >= 0.20
            )
        })

    return pd.DataFrame(results)


# --------------------------------------------------
# 6. Detect categorical drift
# --------------------------------------------------

def detect_categorical_drift(reference_data, current_data):

    feature = "Type"

    # Compare the proportion of each machine category
    categories = sorted(
        set(reference_data[feature].unique())
        | set(current_data[feature].unique())
    )

    reference_distribution = (
        reference_data[feature]
        .value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .values
    )

    current_distribution = (
        current_data[feature]
        .value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .values
    )

    # Small smoothing value prevents division by zero
    epsilon = 0.000001

    reference_distribution = (
        reference_distribution + epsilon
    )

    current_distribution = (
        current_distribution + epsilon
    )

    # Normalise the distributions
    reference_distribution /= reference_distribution.sum()
    current_distribution /= current_distribution.sum()

    # Calculate categorical PSI directly
    psi = np.sum(
        (current_distribution - reference_distribution)
        * np.log(current_distribution / reference_distribution)
    )

    comparison = pd.DataFrame({
        "reference": reference_distribution,
        "current": current_distribution
    }, index=categories)

    comparison.index.name = "Type"

    return {
        "feature": feature,
        "psi": float(psi),
        "drift_detected": bool(psi >= 0.20),
        "distribution": comparison
    }

# --------------------------------------------------
# 7. Generate monitoring report
# --------------------------------------------------

def generate_report(results, categorical_result):

    print("\nNUMERICAL DRIFT RESULTS")
    print("=" * 70)

    print(results.to_string(index=False))

    print("\nCATEGORICAL DRIFT RESULTS")
    print("=" * 70)

    print(categorical_result["distribution"])

    print(
        "\nCategorical PSI:",
        round(categorical_result["psi"], 4)
    )

    print(
        "Categorical drift detected:",
        categorical_result["drift_detected"]
    )

    numerical_drift_count = int(
        results["drift_detected"].sum()
    )

    categorical_drift_count = int(
        categorical_result["drift_detected"]
    )

    total_drift = (
        numerical_drift_count + categorical_drift_count
    )

    print("\nMONITORING SUMMARY")
    print("=" * 70)

    print(f"Numerical features with drift: {numerical_drift_count}")
    print(f"Categorical features with drift: {categorical_drift_count}")

    print(
        "Overall status:",
        "DRIFT DETECTED" if total_drift > 0 else "NO SIGNIFICANT DRIFT"
    )

    results.to_csv(
        OUTPUT_DIR / "numerical_drift_report.csv",
        index=False
    )

    categorical_result["distribution"].to_csv(
        OUTPUT_DIR / "categorical_drift_report.csv"
    )

    # Plot PSI scores
    plt.figure(figsize=(10, 6))

    plt.bar(
        results["feature"],
        results["psi"]
    )

    plt.axhline(
        y=0.20,
        linestyle="--",
        label="PSI drift threshold (0.20)"
    )

    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Population Stability Index")
    plt.title("Machine Data Drift Monitoring")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "drift_monitoring.png",
        dpi=300
    )

    plt.close()

    print(f"\nReports saved to: {OUTPUT_DIR}")


# --------------------------------------------------
# 8. Main execution
# --------------------------------------------------

def main():

    print("Loading reference machine data...")

    reference_data = load_reference_data()

    print("Simulating incoming machine measurements...")

    current_data = simulate_current_data(reference_data)

    print("Checking numerical feature drift...")

    numerical_results = detect_numerical_drift(
        reference_data,
        current_data
    )

    print("Checking categorical feature drift...")

    categorical_results = detect_categorical_drift(
        reference_data,
        current_data
    )

    generate_report(
        numerical_results,
        categorical_results
    )


if __name__ == "__main__":
    main()