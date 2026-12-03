# Industrial Machine Failure Intelligence

An end-to-end predictive maintenance machine learning system that uses industrial sensor measurements to identify machines at risk of failure. The project combines supervised machine learning, model explainability, data drift monitoring, REST API development and Docker containerisation.

## 1. Project Overview

Unexpected equipment failure can lead to production downtime, maintenance costs and operational disruption. Traditional maintenance approaches often rely on fixed maintenance schedules or react only after equipment has failed.

This project explores a predictive maintenance approach using machine operating measurements to estimate the likelihood of machine failure before it occurs.

The system uses a Random Forest classifier trained on the AI4I 2020 Predictive Maintenance Dataset. It exposes predictions through a FastAPI REST API and includes SHAP-based explainability and data drift monitoring.

### Key Features

- Predictive machine failure classification.
- Data preprocessing and feature engineering.
- Class imbalance handling.
- Model evaluation using precision, recall, F1-score and PR-AUC.
- SHAP model explainability.
- Numerical and categorical data drift monitoring.
- REST API built with FastAPI.
- Docker containerisation.
- Automated testing with pytest.

## 2. Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Model explainability | SHAP |
| Statistical monitoring | SciPy |
| Visualisation | Matplotlib |
| API development | FastAPI, Pydantic |
| Model persistence | Joblib |
| Containerisation | Docker, Docker Compose |
| Testing | Pytest |

## 3. Dataset

The project uses the **AI4I 2020 Predictive Maintenance Dataset**, available from the UCI Machine Learning Repository.

Dataset: [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

The dataset contains 10,000 records representing machine operating conditions and failure information.

### Input Features

| Feature | Description |
|---|---|
| Type | Machine quality category (L, M or H) |
| Air temperature [K] | Ambient air temperature |
| Process temperature [K] | Machine process temperature |
| Rotational speed [rpm] | Machine rotational speed |
| Torque [Nm] | Operating torque |
| Tool wear [min] | Accumulated tool wear |

### Target Variable

`Machine failure`

A binary classification target:

- `0`: No machine failure.
- `1`: Machine failure.

The dataset has an imbalanced target distribution, with approximately 3.39% positive failure records.

### Data Preparation

The following columns were excluded from model training:

- `UDI` and `Product ID`: identifiers rather than predictive operating measurements.
- `TWF`, `HDF`, `PWF`, `OSF` and `RNF`: failure-mode indicators that could introduce target leakage.

Numerical features were standardised using `StandardScaler`, while the categorical machine type was encoded using `OneHotEncoder`.

## 4. Machine Learning Approach

A Random Forest classifier was selected to identify patterns between machine operating conditions and failure outcomes.

### Model Configuration

- Algorithm: Random Forest Classifier
- Number of estimators: 300
- Maximum depth: 12
- Minimum samples per leaf: 2
- Class weighting: Balanced
- Random state: 42

Class weighting was used to account for the imbalance between failure and non-failure records.

### Data Splitting

The dataset was divided using stratified sampling:

| Dataset | Percentage |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Testing | 20% |

The validation set was used to compare classification thresholds. The final model was refitted using the full training portion, while the test set remained untouched for final evaluation.

A classification threshold of 0.50 was retained to prioritise identifying potential failures.

## 5. Model Performance

The final model was evaluated on the held-out test dataset.

### Test Results

| Metric | Score |
|---|---:|
| Precision | 0.55 |
| Recall | 0.78 |
| F1-score | 0.65 |
| PR-AUC | 0.7172 |

### Confusion Matrix

| | Predicted: No Failure | Predicted: Failure |
|---|---:|---:|
| Actual: No Failure | 1,889 | 43 |
| Actual: Failure | 15 | 53 |

The model identified 53 of the 68 actual failure cases in the test set, achieving approximately 78% recall.

Recall is particularly relevant in predictive maintenance because missed failures may result in unexpected equipment downtime. However, the model also produces false positives, which could result in unnecessary maintenance inspections.

The precision-recall trade-off should therefore be considered when selecting a deployment threshold.

## 6. Model Explainability with SHAP

SHAP (SHapley Additive exPlanations) was integrated to improve the interpretability of the trained model.

Rather than treating predictions as black-box outputs, SHAP helps explain how individual features contribute to model predictions.

The project generates:

- Global feature importance visualisation.
- SHAP summary plot.
- Individual machine failure explanation using a waterfall plot.

Generated reports are stored in:

`reports/figures/`

These explanations describe the model's behaviour and feature contributions; they do not establish physical causation.

## 7. Data Drift Monitoring

A monitoring component was developed to identify changes in incoming machine measurements compared with the reference training data.

The monitoring implementation uses:

- Kolmogorov-Smirnov (KS) tests for numerical feature distributions.
- Population Stability Index (PSI) for numerical and categorical distribution changes.
- Configured thresholds to flag potential distribution drift.

A controlled simulation was used to test the monitoring system by introducing changes to selected machine measurements.

The simulation identified drift in:

- Air temperature.
- Rotational speed.

The other numerical features and categorical machine type did not trigger drift detection in this experiment.

Generated monitoring reports are stored in:

`reports/monitoring/`

**Note:** The drift experiment uses simulated incoming data. It is not a live industrial monitoring deployment. Distribution drift also does not automatically indicate that model accuracy has deteriorated.

## 8. REST API

FastAPI provides an interface through which applications can submit machine measurements and receive failure predictions.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | API and model health check |
| POST | `/predict` | Predict machine failure risk |

### Example Request

```json
{
  "Type": "M",
  "Air temperature [K]": 298.1,
  "Process temperature [K]": 308.6,
  "Rotational speed [rpm]": 1551,
  "Torque [Nm]": 42.8,
  "Tool wear [min]": 0
}
```

### Example Response

```json
{
  "failure_prediction": 0,
  "failure_probability": 0.0068,
  "risk_level": "LOW",
  "threshold_used": 0.5
}
```

The API validates incoming measurements before passing them to the trained model.

Interactive API documentation is available through Swagger UI at:

`http://localhost:8000/docs`

## 9. Docker Deployment

The API is containerised using Docker to provide a consistent runtime environment.

Docker Compose is used to build and run the service.

### Build the Docker Image

```powershell
docker compose build
```

### Start the Container

```powershell
docker compose up -d
```

### Stop the Container

```powershell
docker compose down
```

The API is exposed on port `8000`.

## 10. Installation and Local Setup

### Prerequisites

- Python 3.13
- Git
- Docker Desktop (for containerised deployment)

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/machine-failure-intelligence.git

cd machine-failure-intelligence
```

### Create a Virtual Environment

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
pip install -r requirements.txt
```

### Add the Dataset

Download the AI4I 2020 dataset from the UCI Machine Learning Repository.

Place the CSV file at:

`data/raw/ai4i2020.csv`

### Train the Model

```powershell
python -m src.train
```

This generates the trained model at:

`models/machine_failure_model.joblib`

### Run the API

```powershell
uvicorn api.main:app --reload
```

Visit `http://localhost:8000/docs` to explore the API.

### Run Model Explainability

```powershell
python -m src.explain
```

### Run Drift Monitoring

```powershell
python -m src.monitor
```

## 11. Automated Testing

Pytest is used to test the project's preprocessing, prediction and API functionality.

Run the test suite:

```powershell
python -m pytest -v
```

The project test suite passed during development.

## 12. Project Structure

```text
machine-failure-intelligence/
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── data/
│   └── raw/
│       └── ai4i2020.csv
│
├── models/
│   └── machine_failure_model.joblib
│
├── reports/
│   ├── figures/
│   └── monitoring/
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── explain.py
│   └── monitor.py
│
├── tests/
│   ├── test_api.py
│   ├── test_prediction.py
│   └── test_preprocessing.py
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-docker.txt
├── pytest.ini
├── .gitignore
├── .dockerignore
└── README.md
```

## 13. System Architecture

```mermaid
flowchart TD
    A[AI4I 2020 Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Random Forest Training]
    D --> E[Trained ML Pipeline]
    E --> F[FastAPI Prediction Service]
    F --> G[Docker Container]
    G --> H[Prediction Response]
    E --> I[SHAP Explainability]
    A --> J[Data Drift Monitoring]
    E --> J
```

## 14. Limitations and Future Improvements

This project demonstrates an end-to-end predictive maintenance workflow, but several limitations remain:

- The model was trained and evaluated using a publicly available simulated industrial dataset.
- Performance on real industrial equipment has not been independently validated.
- Drift monitoring currently uses simulated incoming data.
- Distribution changes do not necessarily indicate a decline in predictive performance.
- The classification threshold may need adjustment depending on operational maintenance requirements.

Potential future improvements include:

- Integration with real industrial IoT sensor streams.
- Real-time monitoring
- Model performance monitoring using labelled production data.
- Automated model retraining and evaluation pipelines.
- Cloud deployment and CI/CD automation.