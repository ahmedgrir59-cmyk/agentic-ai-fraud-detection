from shap_engine.router import shap_confidence_score
from rag.explicit_rag import retrieve_policy

def run_react_decision(prediction, explanation, anomaly):
    fp=prediction['fraud_probability']; shap=explanation['shap_confidence']; amount=float(prediction['row'].get('Amount',0)); an=anomaly['is_anomaly']
    rag=retrieve_policy({'fraud_probability':fp,'shap_confidence':shap,'dbscan_anomaly':an,'amount':amount})
    sc=shap_confidence_score(explanation); rag_score=rag['evidence_score']
    if fp < .25 and not an:
        route='NORMAL_ALLOW'; action='Allow transaction'; severity='LOW'
    elif fp>=.78 and sc>=.55 and (an or rag_score>=.55):
        route='DIRECT_ACTION'; action='Block transaction, freeze card temporarily, create fraud case'; severity='CRITICAL'
    elif fp>=.45 and sc<.55:
        route='SHAP_RECHECK_HUMAN_REVIEW'; action='Send to fraud analyst because explanation confidence is weak'; severity='HIGH'
    elif .25<=fp<.78 and rag_score>=.35:
        route='RAG_ASSISTED_ACTION'; action='Use fraud policy evidence then escalate or verify customer'; severity='MEDIUM'
    else:
        route='HUMAN_REVIEW'; action='Manual review required'; severity='MEDIUM'
    factors={'fraud_probability':fp,'shap_confidence':shap,'dbscan_anomaly':an,'rag_evidence_score':rag_score,'amount_risk':amount>500,'drift_risk':'LOW'}
    return {'route':route,'recommended_action':action,'severity':severity,'routing_factors':factors,'rag':rag}
