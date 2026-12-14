from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
ARTIFACT_DIR = BASE_DIR / 'artifacts'
LOG_DIR = BASE_DIR / 'logs'
DATA_FILE = DATA_DIR / 'creditcard.csv'
ARTIFACT_DIR.mkdir(exist_ok=True); LOG_DIR.mkdir(exist_ok=True); DATA_DIR.mkdir(exist_ok=True)
FEATURE_COLUMNS = ['Time'] + [f'V{i}' for i in range(1,29)] + ['Amount']
TARGET_COLUMN = 'Class'
MODEL_FILE = ARTIFACT_DIR / 'fraud_model.joblib'
SCALER_FILE = ARTIFACT_DIR / 'fraud_scaler.joblib'
ARTIFACTS_FILE = ARTIFACT_DIR / 'fraud_artifacts.joblib'
AUDIT_LOG_FILE = LOG_DIR / 'fraud_audit_logs.csv'
