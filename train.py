"""Fit house price models using only the training rows."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

DATA = Path(__file__).with_name("Housing_Dataset.csv")
NUMERIC = ["area", "bedrooms", "bathrooms", "stories", "parking"]
YES_NO = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]
FEATURES = NUMERIC + YES_NO + ["furnishingstatus"]


def split_data():
    houses = pd.read_csv(DATA)
    return train_test_split(houses, test_size=0.2, random_state=42)


def forest(**settings):
    categories = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    prepare = ColumnTransformer(
        [
            ("numbers", SimpleImputer(strategy="median"), NUMERIC),
            ("categories", categories, YES_NO + ["furnishingstatus"]),
        ]
    )
    return Pipeline(
        [
            ("prepare", prepare),
            ("forest", RandomForestRegressor(random_state=42, **settings)),
        ]
    )


def compare_settings(train):
    search = GridSearchCV(
        forest(),
        {
            "forest__n_estimators": [100, 200],
            "forest__max_depth": [None, 10, 20],
            "forest__min_samples_split": [2, 5],
        },
        cv=5,
        scoring="neg_mean_squared_error",
        error_score="raise",
    )
    return search.fit(train[FEATURES], train.price)


def errors(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "R2": r2_score(actual, predicted),
    }


# The notebook checks these against the five-fold search on the training rows.
SETTINGS = {"n_estimators": 100, "max_depth": 10, "min_samples_split": 5}


def fit_model(train):
    return forest(**SETTINGS).fit(train[FEATURES], train.price)


if __name__ == "__main__":
    train, test = split_data()
    model = fit_model(train)
    print(f"Training rows: {len(train)}, test rows: {len(test)}")
    print(pd.Series(errors(test.price, model.predict(test[FEATURES]))).round(3))
