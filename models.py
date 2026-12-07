"""Plain data classes for RePlan. No solver code here."""
import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

BLOCK = timedelta(minutes=30)  # one study block = 30 minutes


def parse_time(text: str) -> time:
    """'13:30' -> time(13, 30)."""
    hour, minute = text.strip().split(":")
    return time(int(hour), int(minute))


def fmt_time(t: time) -> str:
    return t.strftime("%H:%M")


@dataclass
class Unit:
    """One study unit (a topic group) of a course."""
    id: str
    course_code: str
    name: str
    covers: str
    difficulty: int      # 1 (easy) to 5 (hard)
    est_hours: float
    phase: str           # mid1, mid2, post_mid2, cross or all

    @property
    def blocks_needed(self) -> int:
        # ceil(est_hours * 2) blocks of 30 minutes (round() only removes float noise)
        return math.ceil(round(self.est_hours * 2, 6))


@dataclass
class Course:
    code: str
    name: str
    credit_hours: int
    final_date: date
    exam_start: time
    exam_end: time
    phase_shares: dict          # percent of the final exam per phase
    units: list = field(default_factory=list)
    syllabus_confirmed: bool = True

    def unit_exam_share(self, unit: Unit) -> float:
        """Phase share divided by the number of units in that phase."""
        same_phase = [u for u in self.units if u.phase == unit.phase]
        return self.phase_shares.get(unit.phase, 0) / len(same_phase)


@dataclass
class Session:
    """A block of study time for one unit on one day."""
    unit_id: str
    course_code: str
    day: date
    start: time
    blocks: int
    status: str = "planned"     # planned, done, missed, partial
    done_blocks: int = 0

    @property
    def id(self) -> str:
        # Stable id: the same unit/day/time always gives the same id (used as .ics UID).
        return f"{self.unit_id}-{self.day:%Y%m%d}-{self.start:%H%M}"

    @property
    def start_dt(self) -> datetime:
        return datetime.combine(self.day, self.start)

    @property
    def end_dt(self) -> datetime:
        return self.start_dt + self.blocks * BLOCK

    @property
    def hours(self) -> float:
        return self.blocks / 2

    def to_dict(self) -> dict:
        return {"unit_id": self.unit_id, "course_code": self.course_code,
                "day": self.day.isoformat(), "start": fmt_time(self.start),
                "blocks": self.blocks, "status": self.status,
                "done_blocks": self.done_blocks}

    @staticmethod
    def from_dict(d: dict) -> "Session":
        return Session(d["unit_id"], d["course_code"], date.fromisoformat(d["day"]),
                       parse_time(d["start"]), d["blocks"], d["status"], d["done_blocks"])


@dataclass
class Blocked:
    """A daily time that is never used for study (prayer, meal...)."""
    label: str
    start: time
    end: time


DEFAULT_BLOCKED = [
    ("Dhuhr prayer", "13:00", "13:30"), ("Lunch", "13:30", "14:15"),
    ("Asr prayer", "16:15", "16:45"), ("Maghrib prayer", "17:45", "18:15"),
    ("Isha prayer", "19:30", "20:00"), ("Dinner", "20:00", "20:45"),
]


@dataclass
class Settings:
    """User settings: study window of the day, hours per date, blocked times."""
    day_start: time = time(8, 0)
    day_end: time = time(23, 0)
    default_hours: float = 6
    daily_hours: dict = field(default_factory=dict)   # "2026-12-07" -> hours
    blocked: list = field(default_factory=list)

    @staticmethod
    def default(default_hours: float = 6) -> "Settings":
        blocked = [Blocked(n, parse_time(a), parse_time(b)) for n, a, b in DEFAULT_BLOCKED]
        return Settings(default_hours=default_hours, blocked=blocked)

    def hours_for(self, day: date) -> float:
        return self.daily_hours.get(day.isoformat(), self.default_hours)

    def to_dict(self) -> dict:
        return {"day_start": fmt_time(self.day_start), "day_end": fmt_time(self.day_end),
                "default_hours": self.default_hours, "daily_hours": self.daily_hours,
                "blocked": [{"label": b.label, "start": fmt_time(b.start),
                             "end": fmt_time(b.end)} for b in self.blocked]}

    @staticmethod
    def from_dict(d: dict) -> "Settings":
        return Settings(parse_time(d["day_start"]), parse_time(d["day_end"]),
                        d["default_hours"], d["daily_hours"],
                        [Blocked(b["label"], parse_time(b["start"]), parse_time(b["end"]))
                         for b in d["blocked"]])


@dataclass
class Semester:
    name: str
    timezone: str
    study_start: date
    study_end: date
    default_hours: float
    courses: list
    labs: list = field(default_factory=list)

    def all_units(self) -> list:
        return [u for c in self.courses for u in c.units]

    def unit(self, unit_id: str) -> Unit:
        return next(u for u in self.all_units() if u.id == unit_id)

    def course(self, code: str) -> Course:
        return next(c for c in self.courses if c.code == code)

    @staticmethod
    def from_dict(raw: dict) -> "Semester":
        courses = []
        for c in raw["courses"]:
            units = [Unit(u["id"], c["code"], u["name"], u["covers"], u["difficulty"],
                          u["est_hours"], u["phase"]) for u in c["units"]]
            fe = c["final_exam"]
            courses.append(Course(c["code"], c["name"], c["credit_hours"],
                                  date.fromisoformat(fe["date"]), parse_time(fe["start"]),
                                  parse_time(fe["end"]), c["phase_shares"], units,
                                  c.get("syllabus_confirmed", True)))
        win = raw["study_window"]
        return Semester(raw["semester"], raw["timezone"], date.fromisoformat(win["start"]),
                        date.fromisoformat(win["end"]), raw.get("default_study_hours_per_day", 6),
                        courses, raw.get("labs", []))
