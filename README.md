# Customer Churn Intelligence System

Production-style end-to-end churn intelligence platform with:

- churn prediction
- SHAP explainability
- personalized intervention recommendation
- uplift modeling with two-model approach
- ROI optimization and targeting thresholding
- A/B simulation estimates
- FastAPI serving layer

## Project Structure

```text
churn_prediction/
|-- artifacts/
|-- config/
|   `-- config.yaml
|-- data/
|   |-- raw/
|   |-- processed/
|   `-- synthetic_data_generator.py
|-- logs/
|-- notebooks/
|-- src/
|   |-- api/
|   |-- config/
|   |-- data/
|   |-- decision/
|   |-- explainability/
|   |-- features/
|   |-- models/
|   |-- simulation/
|   |-- uplift/
|   `-- utils/
|-- tests/
|-- main.py
`-- pyproject.toml
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
pip install -e .[dev]
```

## Run End-to-End Pipeline

```bash
python main.py --run-pipeline
```

Outputs generated:

- `data/raw/customers.csv`
- `data/processed/customers_processed.csv`
- `data/processed/decision_scores.csv`
- `artifacts/churn_model.joblib`
- `artifacts/uplift_treatment_model.joblib`
- `artifacts/uplift_control_model.joblib`
- `artifacts/shap_values.npy`
- `artifacts/global_importance.csv`
- `logs/app.log`

## Run API

```bash
python main.py --run-api
```

API endpoints:

- `GET /health`
- `POST /predict`
- `POST /explain`
- `POST /recommend`
- `POST /optimize`

Example request body:

```json
{
  "customer_id": 12001,
  "tenure": 8,
  "usage_frequency": 2.5,
  "last_activity_days": 42,
  "monthly_spend": 110.0,
  "support_tickets": 3,
  "complaints": 2,
  "engagement_score": 28.0
}
```

## Tests

```bash
pytest -q
```
