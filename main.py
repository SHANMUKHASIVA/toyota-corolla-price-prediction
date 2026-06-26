import pandas as pd

from src.preprocessing import preprocess_data

from src.feature_engineering import (
    encode_features,
    scale_features
)

from src.models import (
    train_linear
)

from src.evaluation import evaluate

from src.utils import save_csv


df = pd.read_csv(
    "data/ToyotaCorolla - MLR.csv"
)

df = preprocess_data(df)

df = encode_features(df)

X, y = scale_features(df)

model, scores = train_linear(
    X,
    y
)

result = evaluate(
    model,
    X,
    y
)

print(result)