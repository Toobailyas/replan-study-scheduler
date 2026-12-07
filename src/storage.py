"""Load the semester JSON and save/load the user's edits and sessions."""
import json
from pathlib import Path

from src.models import Semester, Session, Settings


def load_semester(path) -> Semester:
    return Semester.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save_state(path, semester, settings, sessions):
    """Save only what the user can change (small file, base JSON stays untouched)."""
    state = {
        "units": {u.id: {"difficulty": u.difficulty, "est_hours": u.est_hours} for u in semester.all_units()},
        "exam_dates": {c.code: c.final_date.isoformat() for c in semester.courses},
        "settings": settings.to_dict(),
        "sessions": [s.to_dict() for s in sessions],
    }
    Path(path).write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_state(path, semester):
    """Apply saved edits to the semester. Returns (settings, sessions)."""
    path = Path(path)
    if not path.exists():
        return Settings.default(semester.default_hours), []
    state = json.loads(path.read_text(encoding="utf-8"))
    for uid, edit in state["units"].items():
        unit = semester.unit(uid)
        unit.difficulty, unit.est_hours = edit["difficulty"], edit["est_hours"]
    from datetime import date
    for code, iso in state["exam_dates"].items():
        semester.course(code).final_date = date.fromisoformat(iso)
    return Settings.from_dict(state["settings"]), [Session.from_dict(d) for d in state["sessions"]]
