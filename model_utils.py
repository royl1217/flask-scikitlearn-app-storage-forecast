import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib


def get_elasticnet_model():
    return ElasticNet(alpha=0.1, l1_ratio=0.5)


def get_polynomial_model(degree=2):
    return Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("linreg", LinearRegression())
    ])


def train_model(model_training, df):
    df["date"] = pd.to_datetime(df["date"])

    df["day"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_number"] = (df["date"] - df["date"].min()).dt.days

    df["lag_1"] = df["usage_gb"].shift(1)
    df["lag_7"] = df["usage_gb"].shift(7)
    df["rolling_7"] = df["usage_gb"].rolling(7).mean()
    df["rolling_30"] = df["usage_gb"].rolling(30).mean()

    df = df.dropna()

    X = df[[
        "day", "month", "year", "day_of_week", "day_number",
        "lag_1", "lag_7", "rolling_7", "rolling_30"
    ]]
    y = df["usage_gb"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = model_training
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, preds)

    return model, mae, mse, rmse, r2

def predict_next_month(model, df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    last_date = df["date"].max()
    next_month_date = last_date + pd.DateOffset(months=1)

    # Build feature row
    day = next_month_date.day
    month = next_month_date.month
    year = next_month_date.year
    day_of_week = next_month_date.dayofweek
    day_number = (next_month_date - df["date"].min()).days

    lag_1 = df["usage_gb"].iloc[-1]
    lag_7 = df["usage_gb"].iloc[-7] if len(df) >= 7 else lag_1

    rolling_7 = df["usage_gb"].rolling(7).mean().iloc[-1]
    rolling_30 = df["usage_gb"].rolling(30).mean().iloc[-1]

    X_future = pd.DataFrame([[
        day, month, year, day_of_week, day_number,
        lag_1, lag_7, rolling_7, rolling_30
    ]], columns=[
        "day", "month", "year", "day_of_week", "day_number",
        "lag_1", "lag_7", "rolling_7", "rolling_30"
    ])

    prediction = model.predict(X_future)[0]
    return prediction