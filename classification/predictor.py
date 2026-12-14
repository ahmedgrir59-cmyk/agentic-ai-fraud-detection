import joblib, pandas as pd
from config import ARTIFACTS_FILE, FEATURE_COLUMNS

def load_artifacts():
    if not ARTIFACTS_FILE.exists():
        from classification.svm_train import train_pipeline
        return train_pipeline()
    return joblib.load(ARTIFACTS_FILE)

def predict_transaction(values, artifacts=None):
    artifacts=artifacts or load_artifacts(); model=artifacts['model']; scaler=artifacts['scaler']
    row=pd.DataFrame([values], columns=FEATURE_COLUMNS) if not isinstance(values,pd.DataFrame) else values[FEATURE_COLUMNS]
    proba=float(model.predict_proba(scaler.transform(row))[0,1])
    pred=int(proba>=0.45)
    label='FRAUD_TRANSACTION' if pred else 'NORMAL_TRANSACTION'
    confidence=proba if pred else 1-proba
    return {'prediction':label,'class':pred,'fraud_probability':proba,'confidence':float(confidence),'row':row.iloc[0].to_dict()}
