"""Local integration checks without starting Streamlit."""
import ast
from pathlib import Path
import numpy as np
import pandas as pd
from classification.svm_train import train_pipeline
from classification.predictor import predict_transaction
from data.loader import load_creditcard_dataset, dataset_summary
from config import FEATURE_COLUMNS
from clustering.dbscan_fcm import fit_clusters, transaction_anomaly
from shap_engine.shap_calculator import explain_transaction
from decision.react_loop import run_react_decision
from forecasting.sarima_model import fraud_forecast
from drift.detectors import detect_drift
from api.fastapi_app import Transaction, health, predict, decision, batch

def main():
    df=load_creditcard_dataset(); art=train_pipeline(); clusters=fit_clusters(art['scaler'].transform(df[FEATURE_COLUMNS]))
    assert dataset_summary(df)['total'] == len(df)
    tree=ast.parse(Path('dashboard/streamlit_app.py').read_text(encoding='utf-8'))
    names={'user_risk','build_vector','sarima_info','shap_score','fcm_membership_score','intelligent_score_components','norm01'}
    constants={'MERCHANT_RISK','PAYMENT_RISK','CARD_RISK','COUNTRY_RISK','EXAMPLES'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in n.targets)]
    ns=dict(globals()); exec(compile(ast.Module(body=nodes,type_ignores=[]),'helpers','exec'),ns)
    for name,inputs in ns['EXAMPLES'].items():
        row,risk=ns['build_vector'](inputs,df); pred=predict_transaction(row,art); scaled=art['scaler'].transform(row)[0]
        an=transaction_anomaly(scaled,clusters); exp=explain_transaction(row.iloc[0],pred['fraud_probability']); dec=run_react_decision(pred,exp,an)
        info=ns['sarima_info'](df); fcm=ns['fcm_membership_score'](scaled,clusters); score=ns['intelligent_score_components'](pred,exp,an,fcm,info,risk)
        assert 0<=score['total']<=1 and len(score['rows'])==5 and dec['route'] and 0<=pred['fraud_probability']<=1
        print(name.encode('ascii','replace').decode(),round(score['total'],3))
    assert len(fraud_forecast(df)[1])==7; assert 'status' in detect_drift(df.iloc[:100],df.iloc[100:200]); assert health()['status']=='operational'
    t=Transaction(**df.iloc[0][FEATURE_COLUMNS].to_dict()); assert 'fraud_probability' in predict(t); assert 'route' in decision(t); assert len(batch([t]))==1
    print('PASS: 4 demo cases, model, clustering, policy, trend, drift and API functions')
if __name__=='__main__': main()
