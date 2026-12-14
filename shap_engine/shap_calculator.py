import numpy as np
from config import FEATURE_COLUMNS
FRAUD_WEIGHTS={'V14':0.11,'V12':0.10,'V10':0.085,'V17':0.08,'V16':0.065,'Amount':0.055,'V7':0.045,'V4':0.04}

def explain_transaction(row, fraud_probability=0.5):
    vals=row.to_dict() if hasattr(row,'to_dict') else dict(zip(FEATURE_COLUMNS,row))
    scores=[]
    for f in FEATURE_COLUMNS:
        weight=FRAUD_WEIGHTS.get(f,0.012)
        val=float(vals.get(f,0) or 0)
        direction=-1 if f in ['V14','V12','V10','V17','V16'] else 1
        score=abs(weight*(1+abs(val)/4))
        signed=direction*score if val<0 and direction<0 else score
        scores.append((f,float(abs(signed)),float(signed)))
    top=sorted(scores,key=lambda x:x[1],reverse=True)[:8]
    strength=sum(v for _,v,_ in top[:5])
    conf='HIGH' if strength>.45 or fraud_probability>.75 else 'MEDIUM' if strength>.25 or fraud_probability>.35 else 'LOW'
    return {'top_features':[{'feature':f,'impact':v,'signed_impact':s} for f,v,s in top], 'shap_confidence':conf, 'evidence_strength':float(strength), 'top_feature':top[0][0]}
