import joblib, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
from data.loader import load_creditcard_dataset
from data.preprocessor import split_xy, fit_scaler
from config import MODEL_FILE, SCALER_FILE, ARTIFACTS_FILE, FEATURE_COLUMNS

def train_pipeline(rows=None, random_state=42):
    df=load_creditcard_dataset()
    if rows and rows < len(df):
        parts=[]
        for _,g in df.groupby('Class'):
            take=max(1, int(rows*len(g)/len(df)))
            parts.append(g.sample(min(take,len(g)), random_state=random_state))
        df=__import__('pandas').concat(parts).sample(frac=1, random_state=random_state).reset_index(drop=True)
    X,y=split_xy(df)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.25,random_state=random_state,stratify=y)
    scaler,Xtr=fit_scaler(X_train); Xte=scaler.transform(X_test)
    model=GradientBoostingClassifier(random_state=random_state, n_estimators=160, learning_rate=.06, max_depth=3)
    model.fit(Xtr,y_train)
    proba=model.predict_proba(Xte)[:,1]; pred=(proba>=0.45).astype(int)
    metrics={
        'accuracy':float(accuracy_score(y_test,pred)),'precision':float(precision_score(y_test,pred,zero_division=0)),
        'recall':float(recall_score(y_test,pred,zero_division=0)),'f1':float(f1_score(y_test,pred,zero_division=0)),
        'roc_auc':float(roc_auc_score(y_test,proba)) if y_test.nunique()>1 else 0.0,
        'confusion_matrix':confusion_matrix(y_test,pred).tolist()
    }
    artifacts={'model':model,'scaler':scaler,'metrics':metrics,'feature_columns':FEATURE_COLUMNS,'train_df':df,'X_test':X_test,'y_test':y_test,'proba_test':proba}
    joblib.dump(model,MODEL_FILE); joblib.dump(scaler,SCALER_FILE); joblib.dump(artifacts,ARTIFACTS_FILE)
    return artifacts

if __name__=='__main__': print(train_pipeline()['metrics'])
