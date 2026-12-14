def risk_score(probability, shap_strength, anomaly_score): return min(1.0, probability*0.65 + shap_strength*0.2 + anomaly_score*0.15)
