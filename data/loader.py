from pathlib import Path
import numpy as np, pandas as pd
from config import DATA_FILE, FEATURE_COLUMNS, TARGET_COLUMN, DATA_DIR

def make_synthetic_creditcard(n_normal=2500, n_fraud=180, seed=42):
    rng=np.random.default_rng(seed)
    rows=[]
    for cls,n in [(0,n_normal),(1,n_fraud)]:
        time=rng.integers(0,172800,n)
        amount=np.round(rng.lognormal(3.0 if cls==0 else 4.4,1.0,n),2)
        X=rng.normal(0,1,(n,28))
        if cls==1:
            # fraud-like PCA shifts similar to public credit-card fraud patterns
            shifts={10:-3.0,12:-3.4,14:-4.2,16:-2.2,17:-3.1,4:1.2,7:1.4}
            for k,v in shifts.items(): X[:,k-1]+=v+rng.normal(0,.5,n)
        for i in range(n): rows.append([time[i],*X[i].tolist(),amount[i],cls])
    df=pd.DataFrame(rows,columns=FEATURE_COLUMNS+[TARGET_COLUMN]).sample(frac=1,random_state=seed).reset_index(drop=True)
    return df

def load_creditcard_dataset(path=None, allow_synthetic=True):
    p=Path(path) if path else DATA_FILE
    if p.exists():
        df=pd.read_csv(p)
        if df.shape[1]==31 and not set(FEATURE_COLUMNS+[TARGET_COLUMN]).issubset(df.columns):
            df.columns=FEATURE_COLUMNS+[TARGET_COLUMN]
    elif allow_synthetic:
        df=make_synthetic_creditcard()
        df.to_csv(DATA_FILE,index=False)
    else:
        raise FileNotFoundError(f'Missing dataset: {p}')
    missing=[c for c in FEATURE_COLUMNS+[TARGET_COLUMN] if c not in df.columns]
    if missing: raise ValueError(f'Missing required columns: {missing}')
    df=df[FEATURE_COLUMNS+[TARGET_COLUMN]].copy()
    df=df.replace([np.inf,-np.inf],np.nan).fillna(df.median(numeric_only=True))
    df[TARGET_COLUMN]=df[TARGET_COLUMN].astype(int)
    return df

def dataset_summary(df):
    total=len(df); fraud=int(df[TARGET_COLUMN].sum()); normal=total-fraud
    return {'total':total,'fraud':fraud,'normal':normal,'fraud_rate':fraud/max(total,1),'total_amount':float(df.Amount.sum()),'fraud_amount':float(df.loc[df.Class==1,'Amount'].sum())}
