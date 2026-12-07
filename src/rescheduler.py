"""Rescheduler: mark sessions and rebuild the plan from today onwards."""
from src.scheduler import build_problem


class Rescheduler:
    def __init__(self, semester, settings, scheduler, predictor=None):
        self.semester, self.settings, self.scheduler = semester, settings, scheduler
        self.predictor = predictor      # optional ML model (None = ML off)

    def mark(self, sessions, session_id, status, done_blocks=0):
        """Set done / missed / partial. 'done_blocks' is how much was really studied."""
        for s in sessions:
            if s.id == session_id:
                s.status = status
                s.done_blocks = s.blocks if status == "done" else (0 if status == "missed" else done_blocks)

    def rebuild(self, sessions, today, now):
        """Keep frozen sessions (done / missed / partial / already started) unchanged,
        drop the other planned sessions and plan the remaining hours again.
        Unfinished hours of missed/partial sessions come back automatically because
        remaining = blocks needed - blocks done.
        Returns (new_sessions, diff, result)."""
        frozen = [s for s in sessions if s.status != "planned" or s.start_dt < now]
        old_future = [s for s in sessions if s not in frozen]
        problem = build_problem(self.semester, self.settings, today, now, frozen, self.predictor)
        result = self.scheduler.solve(problem)
        return frozen + result.sessions, self.diff(old_future, result.sessions), result

    @staticmethod
    def diff(before, after):
        """Before/after comparison of the changeable sessions."""
        old = {s.id: s for s in before}
        new = {s.id: s for s in after}
        rows = [("removed", s) for i, s in old.items() if i not in new or new[i].blocks != s.blocks]
        rows += [("added", s) for i, s in new.items() if i not in old or old[i].blocks != s.blocks]
        return [{"change": c, "day": s.day.isoformat(), "time": f"{s.start:%H:%M}-{s.end_dt:%H:%M}",
                 "unit": s.unit_id, "hours": s.hours} for c, s in sorted(rows, key=lambda r: (r[1].day, r[1].start))]
