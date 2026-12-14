import pandas as pd
from datetime import datetime
from config import AUDIT_LOG_FILE

def append_audit(transaction_id, amount, fraud_probability, route, action, status='Completed'):
    row={'time':datetime.now().strftime('%Y-%m-%d %H:%M:%S'),'transaction_id':transaction_id,'amount':amount,'fraud_probability':fraud_probability,'route':route,'action':action,'status':status}
    df=pd.DataFrame([row])
    if AUDIT_LOG_FILE.exists(): df=pd.concat([pd.read_csv(AUDIT_LOG_FILE),df],ignore_index=True)
    df.to_csv(AUDIT_LOG_FILE,index=False); return row

def read_audit_logs():
    return pd.read_csv(AUDIT_LOG_FILE) if AUDIT_LOG_FILE.exists() else pd.DataFrame(columns=['time','transaction_id','amount','fraud_probability','route','action','status'])
