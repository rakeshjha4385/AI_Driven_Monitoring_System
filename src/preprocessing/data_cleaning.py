import pandas as pd


def clean_data(df: pd.DataFrame):
    df = df.fillna(0)
    return df