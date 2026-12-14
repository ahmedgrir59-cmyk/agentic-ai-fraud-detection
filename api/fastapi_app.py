from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any
import pandas as pd
from config import FEATURE_COLUMNS
from classification.predictor import load_artifacts, predict_transaction
from clustering.dbscan_fcm import fit_clusters, transaction_anomaly
from data.loader import load_creditcard_dataset
from shap_engine.shap_calculator import explain_transaction
from decision.react_loop import run_react_decision

app=FastAPI(title='Fraud Agentic AI API')
_art=None; _clusters=None; _df=None

def state():
    global _art,_clusters,_df
    if _art is None:
        _art=load_artifacts(); _df=load_creditcard_dataset(); _clusters=fit_clusters(_art['scaler'].transform(_df[FEATURE_COLUMNS]))
    return _art,_clusters,_df

class Transaction(BaseModel):
    Time: float; Amount: float
    V1: float=0; V2: float=0; V3: float=0; V4: float=0; V5: float=0; V6: float=0; V7: float=0; V8: float=0; V9: float=0; V10: float=0; V11: float=0; V12: float=0; V13: float=0; V14: float=0; V15: float=0; V16: float=0; V17: float=0; V18: float=0; V19: float=0; V20: float=0; V21: float=0; V22: float=0; V23: float=0; V24: float=0; V25: float=0; V26: float=0; V27: float=0; V28: float=0

@app.get('/health')
def health(): return {'status':'operational','system':'Fraud Agentic AI'}

@app.post('/predict_transaction')
def predict(t:Transaction):
    art,clusters,df=state(); row=pd.DataFrame([{k:getattr(t,k) for k in FEATURE_COLUMNS}])
    return predict_transaction(row,art)

@app.post('/explain_transaction')
def explain(t:Transaction):
    art,clusters,df=state(); row=pd.DataFrame([{k:getattr(t,k) for k in FEATURE_COLUMNS}]); pred=predict_transaction(row,art)
    return explain_transaction(row.iloc[0], pred['fraud_probability'])

@app.post('/decision_route')
def decision(t:Transaction):
    art,clusters,df=state(); row=pd.DataFrame([{k:getattr(t,k) for k in FEATURE_COLUMNS}]); pred=predict_transaction(row,art)
    an=transaction_anomaly(art['scaler'].transform(row)[0],clusters); exp=explain_transaction(row.iloc[0],pred['fraud_probability'])
    return run_react_decision(pred,exp,an)

@app.post('/batch_audit')
def batch(items:list[Transaction]):
    return [decision(i) for i in items]
