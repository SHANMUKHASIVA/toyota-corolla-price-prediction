import pandas as pd
import numpy as np


def remove_outliers_iqr(df, column):

    # convert column to float first
    df[column] = df[column].astype(float)

    q1 = np.percentile(df[column], 25)
    q3 = np.percentile(df[column], 75)

    iqr = q3 - q1

    upper_limit = q3 + (1.5 * iqr)
    lower_limit = q1 - (1.5 * iqr)

    df.loc[df[column] > upper_limit, column] = float(upper_limit)
    df.loc[df[column] < lower_limit, column] = float(lower_limit)

    return df


def preprocess_data(df):

    cols = [
        "Price",
        "Age_08_04",
        "KM",
        "HP",
        "Automatic",
        "cc",
        "Gears",
        "Weight"
    ]

    for c in cols:
        df = remove_outliers_iqr(df, c)

    return df