"""Five tests for RePlan. Run with: pytest"""
from datetime import datetime
from pathlib import Path

import pytest
from icalendar import Calendar

from src.calendar_export import build_ics
from src.models import Settings
from src.rescheduler import Rescheduler
from src.scheduler import GreedyScheduler, OptimizedScheduler
from src.storage import load_semester

DATA = Path(__file__).resolve().parents[1] / "data" / "semester_fall2026.json"
START = datetime(2026, 12, 6, 0, 0)


@pytest.fixture
def semester():
    return load_semester(DATA)


@pytest.fixture
def plan(semester):
    """A full plan from the real data (short solver time keeps tests fast)."""
    settings = Settings.default(6)
    rs = Rescheduler(semester, settings, OptimizedScheduler(time_limit=3))
    sessions, _, result = rs.rebuild([], START.date(), START)
    return semester, settings, sessions, result


def test_no_day_over_capacity(plan):
    semester, settings, sessions, _ = plan
    per_day = {}
    for s in sessions:
        per_day[s.day] = per_day.get(s.day, 0) + s.blocks
    for day, blocks in per_day.items():
        assert blocks <= settings.hours_for(day) * 2
    # no session touches a blocked time such as a prayer
    for s in sessions:
        for b in settings.blocked:
            assert not (s.start < b.end and b.start < s.end_dt.time())


def test_nothing_after_exam_date(plan):
    semester, _, sessions, _ = plan
    assert sessions
    for s in sessions:
        assert s.day < semester.course(s.course_code).final_date


def test_completed_sessions_never_moved(plan):
    semester, settings, sessions, _ = plan
    day1 = [s for s in sessions if s.day == START.date()]
    day1[0].status, day1[0].done_blocks = "done", day1[0].blocks
    day1[1].status, day1[1].done_blocks = "missed", 0
    before = [s.to_dict() for s in sessions if s.day == START.date()]
    rs = Rescheduler(semester, settings, GreedyScheduler())
    new_sessions, diff, _ = rs.rebuild(sessions, datetime(2026, 12, 7).date(), datetime(2026, 12, 7, 0, 0))
    after = [s.to_dict() for s in new_sessions if s.day == START.date()]
    assert before == after            # yesterday's sessions are identical
    assert isinstance(diff, list)


def test_impossible_case_gives_warning(semester):
    settings = Settings.default(0.5)  # only 30 minutes per day: far too little
    rs = Rescheduler(semester, settings, OptimizedScheduler(time_limit=3))
    _, _, result = rs.rebuild([], START.date(), START)
    assert result.warnings
    assert sum(result.uncovered_hours.values()) > 0


def test_ics_file_is_valid(plan):
    semester, _, sessions, _ = plan
    cal = Calendar.from_ical(build_ics(sessions, semester))
    events = [c for c in cal.walk("VEVENT")]
    assert len(events) == len(sessions)
    uids = [str(e["UID"]) for e in events]
    assert len(set(uids)) == len(uids)            # stable and unique
    assert "Asia/Karachi" in events[0]["DTSTART"].to_ical().decode() + str(events[0]["DTSTART"].params)
