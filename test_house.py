import json
import unittest
from pathlib import Path

import pandas as pd

from app import app
from train import FEATURES, NUMERIC, YES_NO, fit_model, split_data

EXAMPLE = json.loads(Path(__file__).with_name("example.json").read_text())


class HouseTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_split_and_fitted_preprocessing(self):
        train, test = split_data()
        self.assertEqual((len(train), len(test)), (436, 109))
        self.assertTrue(train.index.intersection(test.index).empty)
        self.assertNotIn("price", FEATURES)
        model = fit_model(train)
        prep = model.named_steps["prepare"].named_transformers_
        self.assertEqual(
            list(prep["numbers"].statistics_), list(train[NUMERIC].median())
        )
        categories = prep["categories"][-1].categories_
        for field, values in zip(
            YES_NO + ["furnishingstatus"], categories, strict=True
        ):
            self.assertEqual(set(values), set(train[field].dropna()))

    def test_api_and_notebook_use_the_same_model(self):
        response = self.client.post("/predict", json=EXAMPLE)
        self.assertEqual(response.status_code, 200)
        train, _ = split_data()
        result = fit_model(train).predict(pd.DataFrame([EXAMPLE])[FEATURES])
        self.assertAlmostEqual(response.json["predicted_price"], result[0])
        self.assertGreater(result[0], 0)

    def test_original_flag_format(self):
        flags = {field: EXAMPLE[field] for field in NUMERIC}
        for field in YES_NO:
            flags[field + "_yes"] = int(EXAMPLE[field] == "yes")
        flags["furnishingstatus_semi-furnished"] = 1
        flags["furnishingstatus_unfurnished"] = 0
        self.assertEqual(
            self.client.post("/predict", json=flags).json,
            self.client.post("/predict", json=EXAMPLE).json,
        )
        flags["furnishingstatus_unfurnished"] = 1
        self.assertEqual(self.client.post("/predict", json=flags).status_code, 400)

    def test_bad_inputs(self):
        for data in [
            {},
            [],
            {"area": 10},
            dict(EXAMPLE, price=100),
            dict(EXAMPLE, mainroad="unknown"),
            dict(EXAMPLE, area=-10),
            dict(EXAMPLE, parking=True),
            dict(EXAMPLE, area=10**400),
            dict(EXAMPLE, bedrooms=2.5),
            dict(EXAMPLE, bathrooms=None),
            dict(EXAMPLE, furnishingstatus="maybe"),
        ]:
            with self.subTest(data=data):
                response = self.client.post("/predict", json=data)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.json)
        self.assertEqual(self.client.post("/predict", data="bad").status_code, 400)
