def shap_confidence_score(explanation):
    return {'HIGH':0.9,'MEDIUM':0.55,'LOW':0.25}.get(explanation.get('shap_confidence','LOW'),0.25)
