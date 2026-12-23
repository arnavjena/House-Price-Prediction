"""Estimate a price from one house description."""

import pandas as pd
from flask import Flask, jsonify, request

from train import FEATURES, NUMERIC, YES_NO, fit_model, split_data

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
train, _ = split_data()
model = fit_model(train)

FURNISHING = ["furnished", "semi-furnished", "unfurnished"]
SEMI = "furnishingstatus_semi-furnished"
UNFURNISHED = "furnishingstatus_unfurnished"
FLAGS = [f"{field}_yes" for field in YES_NO] + [SEMI, UNFURNISHED]


def parse_house(data):
    if not isinstance(data, dict):
        raise TypeError("Send one house as a JSON object.")

    # The original notebook sent binary flags. Keep that example working.
    if set(data) == set(NUMERIC + FLAGS):
        if any(data[field] not in (0, 1) for field in FLAGS):
            raise ValueError("Each flag must be 0 or 1.")
        if data[SEMI] and data[UNFURNISHED]:
            raise ValueError("Choose only one furnishing status.")
        house = {field: data[field] for field in NUMERIC}
        for field in YES_NO:
            house[field] = "yes" if data[field + "_yes"] else "no"
        house["furnishingstatus"] = (
            "semi-furnished"
            if data[SEMI]
            else "unfurnished"
            if data[UNFURNISHED]
            else "furnished"
        )
        data = house

    missing = sorted(set(FEATURES) - set(data))
    if missing:
        raise ValueError("Missing fields: " + ", ".join(missing))
    if set(data) != set(FEATURES):
        raise ValueError("Send only the 12 house details in the example.")
    for field in NUMERIC:
        value = data[field]
        minimum = 0 if field == "parking" else 1
        # Tree inputs must fit into a 32-bit float. This also rejects NaN and infinity.
        if type(value) not in (float, int) or not minimum <= value <= 3.4e38:
            raise ValueError(f"{field} must be a finite number of at least {minimum}.")
        if field != "area" and int(value) != value:
            raise ValueError(f"{field} must be a whole number.")
    for field in YES_NO:
        if data[field] not in ("yes", "no"):
            raise ValueError(f"{field} must be yes or no.")
    if data["furnishingstatus"] not in FURNISHING:
        raise ValueError("Use furnished, semi-furnished or unfurnished.")
    return pd.DataFrame([data], columns=FEATURES)


@app.post("/predict")
def predict():
    try:
        house = parse_house(request.get_json(silent=True))
    except (TypeError, ValueError) as error:
        return jsonify(error=str(error)), 400
    return jsonify(predicted_price=float(model.predict(house)[0]))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
