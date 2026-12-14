def weekly_history(df):
    import pandas as pd
    return df.groupby(pd.cut(df['Time'], bins=7))['Class'].sum().tolist()
