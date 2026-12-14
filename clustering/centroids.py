def centroid_drift_score(old_centroids, new_centroids):
    if old_centroids is None or new_centroids is None: return {'status':'NO_BASELINE','score':0.0}
    import numpy as np
    score=float(np.linalg.norm(new_centroids-old_centroids)/(new_centroids.size or 1))
    return {'status':'STABLE' if score<.15 else 'DRIFT_RISING','score':score}
