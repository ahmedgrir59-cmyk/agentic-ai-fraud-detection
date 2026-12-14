import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from config import FEATURE_COLUMNS

def fit_clusters(X_scaled):
    db=DBSCAN(eps=3.2,min_samples=10).fit(X_scaled)
    labels=db.labels_; noise=int((labels==-1).sum()); clusters=len(set(labels))- (1 if -1 in labels else 0)
    km=KMeans(n_clusters=3,random_state=42,n_init=10).fit(X_scaled)
    pca=PCA(n_components=2,random_state=42).fit_transform(X_scaled)
    return {'dbscan':db,'kmeans':km,'labels':labels,'kmeans_labels':km.labels_,'pca':pca,'clusters':clusters,'noise_points':noise,'noise_ratio':float(noise/len(labels))}

def transaction_anomaly(row_scaled, cluster_artifacts):
    db=cluster_artifacts.get('dbscan')
    # DBSCAN no predict: use distance to nearest core point
    if db is None or not hasattr(db,'components_') or len(db.components_)==0: return {'is_anomaly':False,'anomaly_score':0.0}
    d=np.linalg.norm(db.components_-row_scaled.reshape(1,-1),axis=1).min()
    return {'is_anomaly':bool(d>3.2),'anomaly_score':float(min(d/6,1))}
