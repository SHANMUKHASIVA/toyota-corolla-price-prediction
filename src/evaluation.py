from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

import numpy as np


def evaluate(model, X, y):

    pred = model.predict(X)

    r2 = r2_score(y, pred)

    mse = mean_squared_error(
        y,
        pred
    )

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(
        y,
        pred
    )

    return {

        "R2": r2,

        "RMSE": rmse,

        "MAE": mae
    }