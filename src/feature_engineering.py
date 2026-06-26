import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler


def encode_features(df):

    fuel = df[["Fuel_Type"]]

    ohe = OneHotEncoder()

    encoded = ohe.fit_transform(fuel).toarray()

    encoded_df = pd.DataFrame(
        encoded,
        columns=["CNG", "Diesel", "Petrol"]
    )

    df = pd.concat(
        [
            df.drop(df.columns[3], axis=1),
            encoded_df
        ],
        axis=1
    )

    return df


def scale_features(df):

    x = df.drop(
        df.columns[[0, 4, 7, 8]],
        axis=1
    )

    y = df["Price"]

    scaler = StandardScaler()

    x_scaled = scaler.fit_transform(x)

    x_scaled = pd.DataFrame(
        x_scaled,
        columns=x.columns
    )

    return x_scaled, y