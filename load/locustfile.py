import random

import pandas as pd
from locust import HttpUser, between, task

# Real feature rows from the test set, converted to plain Python ints for JSON
_df = pd.read_csv("data/test.csv").drop(columns=["label"])
ROWS = [{k: int(v) for k, v in r.items()} for r in _df.to_dict(orient="records")]


class ApiUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task
    def predict(self):
        self.client.post("/predict", json={"features": random.choice(ROWS)})
