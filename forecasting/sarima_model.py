import pandas as pd, numpy as np

def fraud_forecast(df, periods=7):
    bins=pd.cut(df['Time'], bins=min(14,max(2,len(df)//150)), labels=False)
    hist=df.assign(day=bins).groupby('day')['Class'].sum().astype(float).reset_index(name='fraud_count')
    base=hist['fraud_count'].tail(5).mean() if len(hist) else 1
    forecast=[max(0, base*(1+0.08*np.sin(i))) for i in range(1,periods+1)]
    return hist, forecast
