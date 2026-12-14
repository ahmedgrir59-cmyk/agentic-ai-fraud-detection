POLICIES=[
('high_fraud_probability','Fraud probability above 0.75 with strong SHAP evidence should block the transaction and freeze the card temporarily.'),
('borderline_probability','Borderline fraud probability requires policy evidence and analyst review before irreversible action.'),
('dbscan_noise','DBSCAN anomaly/noise transactions require additional verification because behavior is outside normal clusters.'),
('high_amount','Unusual high amount transactions increase financial exposure and should be escalated when combined with anomaly evidence.'),
('low_shap','Weak SHAP confidence means the model explanation is not reliable enough for direct autonomous action.'),
]
def retrieve_policy(context):
    fp=context.get('fraud_probability',0); anomaly=context.get('dbscan_anomaly',False); shap=context.get('shap_confidence','LOW'); amount=context.get('amount',0)
    hits=[]
    if fp>.75: hits.append(POLICIES[0])
    if .35<=fp<=.75: hits.append(POLICIES[1])
    if anomaly: hits.append(POLICIES[2])
    if amount>500: hits.append(POLICIES[3])
    if shap=='LOW': hits.append(POLICIES[4])
    score=min(1.0,0.22*len(hits)+(.25 if fp>.7 else 0))
    return {'evidence_score':score,'evidence':[{'rule':r,'text':t} for r,t in hits] or [{'rule':'normal','text':'No high-risk policy trigger detected.'}]}
