def vote(evidence): return 'HIGH' if evidence.get('evidence_score',0)>.65 else 'MEDIUM' if evidence.get('evidence_score',0)>.35 else 'LOW'
