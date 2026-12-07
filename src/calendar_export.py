"""Export sessions to an .ics calendar file."""
from datetime import datetime
from zoneinfo import ZoneInfo

from icalendar import Calendar, Event


def build_ics(sessions, semester) -> bytes:
    """One event per session (missed sessions are skipped). The UID comes from the
    session id (unit + day + start time), so importing again updates the same
    events instead of creating duplicates."""
    tz = ZoneInfo(semester.timezone)
    cal = Calendar()
    cal.add("prodid", "-//RePlan//Study Schedule//EN")
    cal.add("version", "2.0")
    cal.add("x-wr-calname", "RePlan study schedule")
    cal.add("x-wr-timezone", semester.timezone)
    for s in sessions:
        if s.status == "missed":
            continue
        unit = semester.unit(s.unit_id)
        event = Event()
        event.add("uid", f"{s.id}@replan.local")
        event.add("dtstamp", datetime.now(ZoneInfo("UTC")))
        event.add("dtstart", s.start_dt.replace(tzinfo=tz))
        event.add("dtend", s.end_dt.replace(tzinfo=tz))
        event.add("summary", f"{s.course_code}: {unit.name}")
        event.add("description", f"Covers: {unit.covers}\nStatus: {s.status}")
        cal.add_component(event)
    return cal.to_ical()
