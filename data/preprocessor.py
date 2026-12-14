from sklearn.preprocessing import StandardScaler
from config import FEATURE_COLUMNS, TARGET_COLUMN

def split_xy(df):
    return df[FEATURE_COLUMNS].astype(float), df[TARGET_COLUMN].astype(int)

def fit_scaler(X):
    scaler=StandardScaler(); return scaler, scaler.fit_transform(X)

def transform_row(row, scaler):
    return scaler.transform(row[FEATURE_COLUMNS].astype(float))
