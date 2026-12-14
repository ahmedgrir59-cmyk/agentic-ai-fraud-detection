# Fraud Intelligence | Agentic AI

A local research prototype for credit-card transaction risk investigation, combining supervised classification, anomaly analysis, policy retrieval and simulated decision routing.

## Run on Windows
Use Python 3.11 or 3.12. Extract the archive, then run `Setup.cmd` and `Start.cmd`. The dashboard opens locally at http://127.0.0.1:8501. Optional API: `.venv\Scripts\python.exe run_api.py` (docs: http://127.0.0.1:8000/docs).

## Workspace
- Overview: dataset indicators, evaluation metrics and workflow.
- Transaction lab: editable scenarios, weighted action score, heuristic feature evidence, clustering, forecast, policy evidence and case details.
- Dataset and Model performance: data explorer, held-out confusion matrix and ROC curve.
- Drift & forecast: earlier/later time-bin comparison and illustrative trend.
- Audit trail: local CSV records of explicitly submitted simulation runs.

## Architecture and limitations
- Gradient Boosting classifier (legacy `svm_train.py` filename), train-only scaling, stratified holdout; threshold 0.45.
- DBSCAN nearest-core anomaly check; K-means with inverse-distance soft membership (not fuzzy C-means).
- Rule-weighted feature magnitudes (not SHAP); rule-based policy retrieval (not LLM-backed RAG).
- Heuristic sinusoidal forecast over time bins (not fitted SARIMA); PSI drift indicator.
- V3 dashboard weighted scoring and original API rules are separate routing implementations, so their recommendations may differ. Scores are not calibrated probabilities. Known limitation: the V3 certainty term increases the action score even for confident normal predictions; the included normal scenario can trigger review. Routing logic is retained for reproducibility, not validated for production. Friendly inputs are mapped to artificial PCA-like features. No actual bank integration, payments, card freezing or external alerts.
- Bundled CSV is generated synthetic data: 2,680 rows (180 fraud labels). Metrics are demonstration-only. Real-world use requires independently validated models, data, security and governance. Replacing the dataset requires deleting old artifacts and retraining.
- Model binaries are regenerated locally and excluded from Git; do not load untrusted joblib files. Audit logs are local and excluded from Git. No license was supplied; confirm ownership and publication permissions before publishing.

## Verification
`python smoke_test.py` trains from the local data and checks predictions, clustering, policy retrieval, forecast, drift, API calls and dashboard scoring helpers. Browser-level Streamlit validation is separate.
