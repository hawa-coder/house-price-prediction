import pandas as pd

def clean_data(df):
    """Drop unnecessary columns and fill missing values."""
    cols_to_drop = ["id", "date", "zipcode", "lat", "long"]
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')
    df.fillna(df.median(numeric_only=True), inplace=True)
    return df

def get_features_target(df):
    X = df.drop("price", axis=1)
    y = df["price"]
    return X, y