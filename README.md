# Set 11 — Payment Gateway SLA Breach Prediction
Run using Python 3.10+:
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
python src/make_report.py
uvicorn src.api:app --port 8000
```
API demo in second terminal: `python src/demo_api.py`
Batch prediction: `python src/predict.py --input sample_input.csv --output predictions.csv`
Prefect flow: `python src/flow.py`
Tests: `pytest -q`

V1: 800 records seed 42; V2: 400 seed 43. Split per version 60/20/20 seed 21.
Model selection uses validation macro F1. record_id is identifier only.
