"""ML part of RePlan: a logistic regression that predicts the chance you finish a session.

IMPORTANT: there is no real history yet, so the model is trained on SYNTHETIC
(simulated) data made by generate_synthetic_data(). It is NOT real student data.
Once the Track tab has real done/missed history, the same class can be trained on it.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["hour", "blocks", "difficulty", "day_hours"]
DATA_LABEL = "SYNTHETIC (simulated) data, not real student history"


def generate_synthetic_data(n=3000, seed=42) -> pd.DataFrame:
    """Simulate past sessions. The hidden rule we plant (the model must rediscover it):
    finishing is less likely late at night, very early, for hard units,
    for long sessions and on days with many study hours. Noise makes it realistic."""
    rng = np.random.default_rng(seed)
    hour = rng.uniform(8, 23, n)
    blocks = rng.integers(1, 5, n)
    difficulty = rng.integers(1, 6, n)
    day_hours = rng.uniform(1, 10, n)
    logit = (2.2 - 0.9 * np.maximum(0, hour - 19) - 0.5 * np.maximum(0, 9 - hour)
             - 0.35 * (difficulty - 3) - 0.25 * (blocks - 2)
             - 0.25 * np.maximum(0, day_hours - 4) + rng.normal(0, 0.5, n))
    done = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"hour": hour, "blocks": blocks, "difficulty": difficulty,
                         "day_hours": day_hours, "done": done, "source": "SYNTHETIC"})


class CompletionPredictor:
    """StandardScaler + LogisticRegression with a train/test split."""

    def __init__(self, seed=42):
        self.seed = seed
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        self.metrics = {}

    def train(self, data=None) -> dict:
        data = generate_synthetic_data(seed=self.seed) if data is None else data
        x_train, x_test, y_train, y_test = train_test_split(
            data[FEATURES], data["done"], test_size=0.25, random_state=self.seed,
            stratify=data["done"])                       # 75% train, 25% test
        self.model.fit(x_train, y_train)
        pred = self.model.predict(x_test)
        majority = int(y_train.mean() >= 0.5)            # dumb baseline: always guess the common class
        self.metrics = {"n_train": len(x_train), "n_test": len(x_test),
                        "accuracy": accuracy_score(y_test, pred),
                        "precision": precision_score(y_test, pred),
                        "recall": recall_score(y_test, pred),
                        "baseline_accuracy": accuracy_score(y_test, [majority] * len(y_test)),
                        "data": DATA_LABEL}
        return self.metrics

    def probability_many(self, rows) -> np.ndarray:
        """rows = list of (hour, blocks, difficulty, day_hours) -> chance of finishing each."""
        frame = pd.DataFrame(rows, columns=FEATURES)
        return self.model.predict_proba(frame)[:, 1]

    def probability(self, hour, blocks, difficulty, day_hours) -> float:
        return float(self.probability_many([(hour, blocks, difficulty, day_hours)])[0])

    def coefficients(self) -> pd.DataFrame:
        """Scaled coefficients: negative = lowers the chance of finishing."""
        coef = self.model[-1].coef_[0]
        return pd.DataFrame({"feature": FEATURES, "coefficient": coef.round(3)})
