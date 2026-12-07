"""Schedulers: Greedy and Optimized (CP-SAT). Both work on the same Problem."""
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ortools.sat.python import cp_model

from src.models import BLOCK, Session

MAX_BLOCKS_PER_UNIT_DAY = 4   # at most 2 hours of one unit per day
LOAD_PENALTY = 3              # cost of each block added to the busiest day


# ---------------------------------------------------------------- priority
def unit_priority(course, unit, today) -> float:
    """credit_hours * unit_exam_share * (difficulty / 3) * urgency."""
    days_until_exam = (course.final_date - today).days
    urgency = 1 / max(days_until_exam, 1)
    return course.credit_hours * course.unit_exam_share(unit) * (unit.difficulty / 3) * urgency


# ---------------------------------------------------------------- free time
def free_slots(semester, settings, today, now, frozen):
    """Return {day: [start datetimes of free 30-min slots]}.
    A slot is free if it is inside the study window of the day, not blocked
    (prayers, meals), not during an exam (+30 min), not in the past and not
    already used by a frozen (done/missed/past) session. The list is cut to
    the hours the user allows for that date."""
    taken, used_blocks = set(), defaultdict(int)
    for s in frozen:
        taken.update(s.start_dt + i * BLOCK for i in range(s.blocks))
        used_blocks[s.day] += s.blocks
    exams = defaultdict(list)
    for c in semester.courses:  # exam time + 30 minutes to leave the hall
        exams[c.final_date].append((c.exam_start, (datetime.combine(c.final_date, c.exam_end) + BLOCK).time()))

    slots, day = {}, max(semester.study_start, today)
    while day <= semester.study_end:
        busy = [(b.start, b.end) for b in settings.blocked] + exams.get(day, [])
        capacity = max(0, int(settings.hours_for(day) * 2) - used_blocks[day])
        t, end, free = datetime.combine(day, settings.day_start), datetime.combine(day, settings.day_end), []
        while t + BLOCK <= end:
            t_end = (t + BLOCK).time()
            clash = any(t.time() < b_end and b_start < t_end for b_start, b_end in busy)
            if t >= now and t not in taken and not clash:
                free.append(t)
            t += BLOCK
        slots[day] = free[:capacity]
        day += timedelta(days=1)
    return slots


# ---------------------------------------------------------------- problem
class Problem:
    """Everything a scheduler needs: units, blocks still needed, free slots, values."""

    def __init__(self, semester, slots, remaining, today, predictor=None):
        self.semester, self.slots, self.today = semester, slots, today
        self.units, self.need, self.priority, self.value, self.days = [], {}, {}, {}, {}
        for course in semester.courses:
            for unit in course.units:
                blocks = remaining.get(unit.id, 0)
                if blocks <= 0:
                    continue
                p = unit_priority(course, unit, today)
                self.units.append((course, unit))
                self.need[unit.id] = blocks
                self.priority[unit.id] = p
                # integer value of ONE block: the unit's total value does not depend on its length
                self.value[unit.id] = max(1, round(100 * p / blocks))
                # only days strictly BEFORE the exam date and with free time
                self.days[unit.id] = [d for d in sorted(slots) if d < course.final_date and slots[d]]
        self.block_val = self._block_values(predictor)

    def _block_values(self, predictor):
        """Integer value of one block of a unit on a given day.
        Without ML it is just the unit value. With the ML predictor it is
        unit value * chance of finishing a session on that day (day's average
        free hour, day's free hours as load), so the solver prefers days where
        you are likely to really finish."""
        keys, rows = [], []
        for course, unit in self.units:
            for day in self.days[unit.id]:
                hours = [t.hour + t.minute / 60 for t in self.slots[day]]
                keys.append((unit.id, day))
                rows.append((sum(hours) / len(hours), min(4, self.need[unit.id]),
                             unit.difficulty, len(hours) / 2))
        chance = predictor.probability_many(rows) if predictor and rows else [1.0] * len(rows)
        return {k: max(1, round(self.value[k[0]] * c)) for k, c in zip(keys, chance)}


def build_problem(semester, settings, today, now, frozen, predictor=None):
    """Remaining blocks = blocks needed - blocks already done in frozen sessions."""
    done = defaultdict(int)
    for s in frozen:
        done[s.unit_id] += s.done_blocks
    remaining = {u.id: u.blocks_needed - done[u.id] for u in semester.all_units()}
    return Problem(semester, free_slots(semester, settings, today, now, frozen), remaining, today, predictor)


# ---------------------------------------------------------------- result
@dataclass
class ScheduleResult:
    scheduler: str
    sessions: list
    uncovered_hours: dict          # course code -> hours not scheduled
    warnings: list
    value_total: int               # sum of block value * blocks scheduled
    max_load: int                  # blocks on the busiest day
    status: str = ""
    allocation: dict = field(default_factory=dict)


def allocation_to_sessions(problem, allocation):
    """Turn {(unit, day): blocks} into sessions with clock times.
    Units of a day are placed in priority order into that day's free slots."""
    per_day = defaultdict(list)
    for (uid, day), n in allocation.items():
        if n > 0:
            per_day[day].append((uid, n))
    sessions = []
    for day, items in per_day.items():
        items.sort(key=lambda it: (-problem.priority[it[0]], it[0]))
        slots, pos = problem.slots[day], 0
        for uid, n in items:
            run = slots[pos:pos + n]
            pos += n
            code = problem.semester.unit(uid).course_code
            start, count = run[0], 1
            for prev, cur in zip(run, run[1:]):
                if cur - prev == BLOCK:      # still contiguous
                    count += 1
                else:                        # gap (prayer, meal): new session
                    sessions.append(Session(uid, code, day, start.time(), count))
                    start, count = cur, 1
            sessions.append(Session(uid, code, day, start.time(), count))
    return sorted(sessions, key=lambda s: s.start_dt)


class BaseScheduler:
    name = "base"

    def allocate(self, problem):
        raise NotImplementedError

    def solve(self, problem) -> ScheduleResult:
        allocation, status = self.allocate(problem)
        sessions = allocation_to_sessions(problem, allocation)
        scheduled = defaultdict(int)
        load = defaultdict(int)
        for (uid, day), n in allocation.items():
            scheduled[uid] += n
            load[day] += n
        uncovered, warnings = defaultdict(float), []
        for course, unit in problem.units:
            missing = problem.need[unit.id] - scheduled[unit.id]
            uncovered[course.code] += missing / 2
        for course in problem.semester.courses:
            hours = uncovered.get(course.code, 0)
            if hours > 0:
                warnings.append(f"{course.code}: {hours:g} h cannot be scheduled before the exam "
                                f"on {course.final_date}. Add study hours or free time.")
        value = sum(problem.block_val[u, d] * n for (u, d), n in allocation.items())
        return ScheduleResult(self.name, sessions, dict(uncovered), warnings, value,
                              max(load.values(), default=0), status, allocation)


# ---------------------------------------------------------------- greedy
class GreedyScheduler(BaseScheduler):
    """Highest priority unit first; fill its earliest days (max 4 blocks per day)."""
    name = "Greedy"

    def allocate(self, problem):
        capacity = {d: len(s) for d, s in problem.slots.items()}
        allocation = {}
        order = sorted(problem.units, key=lambda cu: -problem.priority[cu[1].id])
        for _, unit in order:
            left = problem.need[unit.id]
            for day in problem.days[unit.id]:
                take = min(MAX_BLOCKS_PER_UNIT_DAY, left, capacity[day])
                if take > 0:
                    allocation[(unit.id, day)] = take
                    capacity[day] -= take
                    left -= take
                if left == 0:
                    break
        return allocation, "greedy"


# ---------------------------------------------------------------- CP-SAT
class OptimizedScheduler(BaseScheduler):
    name = "Optimized"

    def __init__(self, time_limit=10):
        self.time_limit = time_limit

    def allocate(self, problem):
        model = cp_model.CpModel()
        capacity = {d: len(s) for d, s in problem.slots.items()}

        # VARIABLE x[unit, day] = number of 30-min blocks of that unit on that day.
        # It is only created for days BEFORE the unit's exam date (so nothing can
        # be placed after the exam). Upper bound = max 4 blocks per unit per day
        # (and never more than the day's free blocks).
        x = {}
        for _, unit in problem.units:
            for day in problem.days[unit.id]:
                ub = min(MAX_BLOCKS_PER_UNIT_DAY, capacity[day])
                x[unit.id, day] = model.NewIntVar(0, ub, f"x_{unit.id}_{day}")

        # CONSTRAINT 1: blocks placed on a day <= that day's free blocks.
        # VARIABLE max_load = the busiest day (used in the objective).
        max_load = model.NewIntVar(0, max(capacity.values(), default=0), "max_load")
        for day in capacity:
            day_total = sum(v for (u, d), v in x.items() if d == day)
            model.Add(day_total <= capacity[day])
            model.Add(day_total <= max_load)

        # CONSTRAINT 2: total blocks of a unit <= blocks it needs. Using <= (not ==)
        # means "schedule nothing" is always valid, so the model is always feasible.
        for _, unit in problem.units:
            model.Add(sum(x[unit.id, d] for d in problem.days[unit.id]) <= problem.need[unit.id])

        # OBJECTIVE (all integers): maximise sum(value per block * blocks scheduled)
        # minus LOAD_PENALTY * max_load. The first part prefers units with more
        # marks at stake when time is short (and, with ML on, days where you are
        # likely to finish); the penalty spreads work evenly.
        model.Maximize(sum(problem.block_val[u, d] * v for (u, d), v in x.items())
                       - LOAD_PENALTY * max_load)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit
        solver.parameters.num_workers = 4
        status = solver.Solve(model)
        name = solver.StatusName(status)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return {}, name
        return {k: solver.Value(v) for k, v in x.items() if solver.Value(v) > 0}, name


# ---------------------------------------------------------------- coverage
def coverage(semester, sessions, now):
    """Per course hours: total, done, planned (future), uncovered, remaining."""
    rows = []
    for course in semester.courses:
        total = sum(u.blocks_needed for u in course.units) / 2
        mine = [s for s in sessions if s.course_code == course.code]
        done = sum(s.done_blocks for s in mine) / 2
        planned = sum(s.blocks for s in mine if s.status == "planned" and s.start_dt >= now) / 2
        rows.append({"course": course.code, "total_h": total, "done_h": done,
                     "planned_h": planned, "uncovered_h": max(0, total - done - planned),
                     "remaining_h": total - done})
    return rows


def coverage_warnings(semester, rows):
    out = []
    for r in rows:
        if r["uncovered_h"] > 0:
            exam = semester.course(r["course"]).final_date
            out.append(f"{r['course']}: {r['uncovered_h']:g} h are not covered by the plan (exam {exam}).")
    return out
