from sklearn.linear_model import (
    LinearRegression,
    LassoCV,
    RidgeCV,
    Lasso,
    Ridge
)

from sklearn.model_selection import (
    ShuffleSplit,
    cross_validate
)

import numpy as np


def train_linear(X, y):

    model = LinearRegression()

    cv = ShuffleSplit(
        n_splits=500,
        test_size=0.2,
        random_state=42
    )

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring="r2",
        return_train_score=True
    )

    model.fit(X, y)

    return model, scores


def train_lasso(X, y):

    cv = ShuffleSplit(
        n_splits=100,
        test_size=0.2,
        random_state=42
    )

    model = LassoCV(
        cv=cv,
        random_state=42
    )

    model.fit(X, y)

    final = Lasso(
        alpha=model.alpha_
    )

    final.fit(X, y)

    return final


def train_ridge(X, y):

    cv = ShuffleSplit(
        n_splits=100,
        test_size=0.2,
        random_state=42
    )

    model = RidgeCV(
        cv=cv
    )

    model.fit(X, y)

    final = Ridge(
        alpha=model.alpha_
    )

    final.fit(X, y)

    return final