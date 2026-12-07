"""Tests for the ML part (synthetic data only). Run with: pytest"""
from datetime import datetime
from pathlib import Path

from src.models import Settings
from src.predictor import FEATURES, CompletionPredictor, generate_synthetic_data
from src.rescheduler import Rescheduler
from src.scheduler import OptimizedScheduler
from src.storage import load_semester

DATA = Path(__file__).resolve().parents[1] / "data" / "semester_fall2026.json"


def test_synthetic_data_is_labelled_and_valid():
    df = generate_synthetic_data(500)
    assert set(df["source"]) == {"SYNTHETIC"}
    assert set(df["done"]) <= {0, 1} and list(df[FEATURES].columns) == FEATURES


def test_train_test_split_and_beats_baseline():
    model = CompletionPredictor()
    m = model.train()
    assert m["n_train"] + m["n_test"] == 3000 and m["n_test"] == 750   # 75/25 split
    assert m["accuracy"] > m["baseline_accuracy"]


def test_model_learns_late_night_is_worse():
    model = CompletionPredictor()
    model.train()
    assert model.probability(10, 2, 3, 5) > model.probability(22.5, 2, 3, 5)


def test_planner_with_ml_is_still_valid():
    semester = load_semester(DATA)
    model = CompletionPredictor()
    model.train()
    start = datetime(2026, 12, 6)
    rs = Rescheduler(semester, Settings.default(6), OptimizedScheduler(time_limit=3), model)
    sessions, _, _ = rs.rebuild([], start.date(), start)
    assert sessions
    assert all(s.day < semester.course(s.course_code).final_date for s in sessions)
