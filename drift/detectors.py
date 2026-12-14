import numpy as np

def psi(expected, actual, buckets=10):
    expected=np.asarray(expected); actual=np.asarray(actual)
    qs=np.percentile(expected, np.linspace(0,100,buckets+1)); qs=np.unique(qs)
    if len(qs)<3: return 0.0
    e,_=np.histogram(expected,bins=qs); a,_=np.histogram(actual,bins=qs)
    e=e/max(e.sum(),1)+1e-6; a=a/max(a.sum(),1)+1e-6
    return float(np.sum((a-e)*np.log(a/e)))

def detect_drift(reference_df, current_df):
    p_amount=psi(reference_df['Amount'], current_df['Amount'])
    fraud_delta=abs(float(reference_df['Class'].mean())-float(current_df['Class'].mean())) if 'Class' in current_df else 0.0
    status='CRITICAL' if p_amount>.35 or fraud_delta>.05 else 'RISING' if p_amount>.2 else 'STABLE'
    return {'psi_amount':p_amount,'fraud_ratio_delta':fraud_delta,'status':status,'recommendation':'Retrain model' if status!='STABLE' else 'Stable'}
