"""RePlan - study schedule optimizer. Run with: streamlit run app.py"""
from datetime import date, datetime, time, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.calendar_export import build_ics
from src.models import Blocked, fmt_time, parse_time
from src.predictor import CompletionPredictor
from src.rescheduler import Rescheduler
from src.scheduler import GreedyScheduler, OptimizedScheduler, coverage, coverage_warnings, unit_priority
from src.storage import load_semester, load_state, save_state

DATA = Path(__file__).parent / "data"
SEMESTER_FILE, STATE_FILE = DATA / "semester_fall2026.json", DATA / "state.json"
COLORS = ["#cfe8ff", "#d8f5d0", "#ffe3b8", "#f3d1f4", "#ffd0d0"]  # one pastel colour per course

st.set_page_config(page_title="RePlan", layout="wide")

# ---- load data once per browser session
if "semester" not in st.session_state:
    semester = load_semester(SEMESTER_FILE)
    settings, sessions = load_state(STATE_FILE, semester)
    model = CompletionPredictor()
    metrics = model.train()   # trained on SYNTHETIC data (takes a moment)
    st.session_state.update(semester=semester, settings=settings, sessions=sessions,
                            results={}, last_diff=None, ics=None, model=model, metrics=metrics)
sem, settings = st.session_state.semester, st.session_state.settings
color_of = {c.code: COLORS[i % len(COLORS)] for i, c in enumerate(sem.courses)}


def persist():
    save_state(STATE_FILE, sem, settings, st.session_state.sessions)


def make_scheduler(name):
    return OptimizedScheduler(time_limit=10) if name == "Optimized" else GreedyScheduler()


# ---- sidebar
st.sidebar.title("RePlan")
active = st.sidebar.radio("Scheduler used for the plan", ["Optimized", "Greedy"])
compare = st.sidebar.toggle("Compare Greedy vs Optimized")
use_ml = st.sidebar.toggle("Use ML completion predictor (trained on SYNTHETIC data)", value=True)
predictor = st.session_state.model if use_ml else None
real_today = date.today()
today = st.sidebar.date_input("Today (plan from this date)",
                              value=min(max(real_today, sem.study_start), sem.study_end))
default_time = datetime.now().time().replace(second=0, microsecond=0) if today == real_today else time(0, 0)
now = datetime.combine(today, st.sidebar.time_input("Current time", value=default_time))

tab_setup, tab_time, tab_track, tab_dash = st.tabs(["Setup", "Timetable", "Track", "Dashboard"])

# ================================================================ 1. SETUP
with tab_setup:
    st.subheader("Final exam dates")
    for col, c in zip(st.columns(len(sem.courses)), sem.courses):
        c.final_date = col.date_input(c.code, value=c.final_date, key=f"exam_{c.code}")

    st.subheader("Units: hours and difficulty")
    unit_df = pd.DataFrame([{"id": u.id, "course": u.course_code, "unit": u.name,
                             "difficulty": u.difficulty, "est_hours": u.est_hours}
                            for u in sem.all_units()])
    edited = st.data_editor(unit_df, hide_index=True, key="unit_editor",
                            disabled=["id", "course", "unit"],
                            column_config={"difficulty": st.column_config.NumberColumn(min_value=1, max_value=5, step=1),
                                           "est_hours": st.column_config.NumberColumn(min_value=0.5, max_value=20, step=0.5)})
    for _, row in edited.iterrows():
        unit = sem.unit(row["id"])
        unit.difficulty, unit.est_hours = int(row["difficulty"]), float(row["est_hours"])

    st.subheader("Why the planner picks what it picks")
    st.caption("priority = credit_hours x exam share x (difficulty / 3) x urgency. "
               "Value per block = round(100 x priority / blocks), so long units are not favoured just for being long.")
    rows = []
    for c in sem.courses:
        for u in c.units:
            p = unit_priority(c, u, today)
            rows.append({"unit": u.id, "course": c.code, "phase": u.phase,
                         "exam share %": round(c.unit_exam_share(u), 2), "difficulty": u.difficulty,
                         "blocks": u.blocks_needed, "days to exam": (c.final_date - today).days,
                         "priority": round(p, 3), "value per block": max(1, round(100 * p / u.blocks_needed))})
    st.dataframe(pd.DataFrame(rows).sort_values("priority", ascending=False), hide_index=True)

    st.subheader("Study hours per date")
    settings.default_hours = st.number_input("Default hours per day", 0.0, 16.0, float(settings.default_hours), 0.5)
    days = [sem.study_start + timedelta(days=i) for i in range((sem.study_end - sem.study_start).days + 1)]
    hours_df = pd.DataFrame({"date": [d.isoformat() for d in days], "hours": [settings.hours_for(d) for d in days]})
    hours_edit = st.data_editor(hours_df, hide_index=True, disabled=["date"], key="hours_editor",
                                column_config={"hours": st.column_config.NumberColumn(min_value=0.0, max_value=16.0, step=0.5)})
    settings.daily_hours = {r["date"]: float(r["hours"]) for _, r in hours_edit.iterrows()}

    st.subheader("Daily window and blocked times (prayers, meals)")
    c1, c2 = st.columns(2)
    try:
        settings.day_start = parse_time(c1.text_input("Day starts (HH:MM)", fmt_time(settings.day_start)))
        settings.day_end = parse_time(c2.text_input("Day ends (HH:MM)", fmt_time(settings.day_end)))
        blocked_df = pd.DataFrame([{"label": b.label, "start": fmt_time(b.start), "end": fmt_time(b.end)}
                                   for b in settings.blocked])
        blocked_edit = st.data_editor(blocked_df, num_rows="dynamic", hide_index=True, key="blocked_editor")
        settings.blocked = [Blocked(str(r["label"]), parse_time(r["start"]), parse_time(r["end"]))
                            for _, r in blocked_edit.dropna().iterrows()]
    except ValueError:
        st.error("Use the time format HH:MM, for example 13:30.")

    if st.button("Generate plan", type="primary"):
        with st.spinner("Solving..."):
            names = ["Greedy", "Optimized"] if compare else [active]
            results = {}
            for name in names:
                _, _, results[name] = Rescheduler(sem, settings, make_scheduler(name), predictor).rebuild([], today, now)
            st.session_state.results = results
            st.session_state.sessions = results[active if active in results else names[0]].sessions
            st.session_state.last_diff, st.session_state.ics = None, None
            persist()
        st.success(f"Plan created with {len(st.session_state.sessions)} sessions. See the Timetable tab.")

sessions = st.session_state.sessions
unit_name = {u.id: u.name for u in sem.all_units()}

# ================================================================ 2. TIMETABLE
with tab_time:
    if not sessions:
        st.info("No plan yet. Press 'Generate plan' in the Setup tab.")
    else:
        st.markdown(" ".join(f"<span style='background:{color_of[c.code]};color:#111;padding:2px 8px;"
                             f"border-radius:4px'>{c.code}</span>" for c in sem.courses), unsafe_allow_html=True)
        plan_days = sorted({s.day for s in sessions})
        day = st.selectbox("Day", plan_days, format_func=lambda d: d.strftime("%a %d %b %Y"), key="tt_day")
        day_sessions = sorted([s for s in sessions if s.day == day], key=lambda s: s.start)
        day_hours = sum(s.hours for s in day_sessions)
        table = pd.DataFrame([{"Time": f"{s.start:%H:%M} - {s.end_dt:%H:%M}", "Course": s.course_code,
                               "Unit": unit_name[s.unit_id], "Hours": s.hours, "Status": s.status}
                              for s in day_sessions])
        if use_ml and day_sessions:   # ML: chance of finishing each session (synthetic model)
            chance = st.session_state.model.probability_many(
                [(s.start.hour + s.start.minute / 60, s.blocks, sem.unit(s.unit_id).difficulty, day_hours)
                 for s in day_sessions])
            table["Done chance"] = [f"{c:.0%}" for c in chance]
        st.dataframe(table.style.apply(lambda r: [f"background-color:{color_of[r['Course']]};color:#111"] * len(r), axis=1),
                     hide_index=True)
        for c in sem.courses:
            if c.final_date == day:
                st.warning(f"{c.code} final exam today {fmt_time(c.exam_start)}-{fmt_time(c.exam_end)}.")

        st.divider()
        if st.button("Export to calendar"):
            st.session_state.ics = build_ics(sessions, sem)
        if st.session_state.ics:
            st.download_button("Download replan_schedule.ics", st.session_state.ics,
                               file_name="replan_schedule.ics", mime="text/calendar")

# ================================================================ 3. TRACK
with tab_track:
    if not sessions:
        st.info("No plan yet.")
    else:
        plan_days = sorted({s.day for s in sessions})
        start_index = next((i for i, d in enumerate(plan_days) if d >= today), 0)
        day = st.selectbox("Day", plan_days, index=start_index, key="track_day",
                           format_func=lambda d: d.strftime("%a %d %b %Y"))
        for s in sorted([s for s in sessions if s.day == day], key=lambda s: s.start):
            cols = st.columns([4, 1.3, 1, 1, 1])
            cols[0].markdown(f"**{s.start:%H:%M}-{s.end_dt:%H:%M}** {s.course_code}: {unit_name[s.unit_id]}  \n"
                             f"status: `{s.status}` ({s.done_blocks}/{s.blocks} blocks done)")
            part = cols[1].number_input("Blocks done", 0, max(s.blocks - 1, 0), 0, key=f"part_{s.id}",
                                        label_visibility="collapsed")
            action = None
            if cols[2].button("Done", key=f"done_{s.id}"):
                action = ("done", 0)
            if cols[3].button("Missed", key=f"miss_{s.id}"):
                action = ("missed", 0)
            if cols[4].button("Partial", key=f"part_btn_{s.id}"):
                action = ("partial", part)
            if action:
                rs = Rescheduler(sem, settings, make_scheduler(active), predictor)
                rs.mark(sessions, s.id, action[0], action[1])
                if action[0] in ("missed", "partial"):  # unfinished work: rebuild the plan
                    st.session_state.sessions, st.session_state.last_diff, _ = rs.rebuild(sessions, today, now)
                persist()
                st.rerun()

        if st.session_state.last_diff is not None:
            st.subheader("Plan changes after the last reschedule (before / after)")
            if st.session_state.last_diff:
                st.dataframe(pd.DataFrame(st.session_state.last_diff), hide_index=True)
            else:
                st.write("No sessions changed.")

# ================================================================ 4. DASHBOARD
with tab_dash:
    if not sessions:
        st.info("No plan yet.")
    else:
        rows = coverage(sem, sessions, now)
        for w in coverage_warnings(sem, rows):
            st.warning(w)
        for c in sem.courses:
            if not c.syllabus_confirmed:
                st.info(f"{c.code}: syllabus not confirmed in the data file.")
        fig, ax = plt.subplots(figsize=(8, 3.5))
        codes = [r["course"] for r in rows]
        left = [0] * len(rows)
        for key, label, colour in [("done_h", "Done", "#4caf50"), ("planned_h", "Planned", "#64b5f6"),
                                   ("uncovered_h", "Not covered", "#e57373")]:
            vals = [r[key] for r in rows]
            ax.barh(codes, vals, left=left, label=label, color=colour)
            left = [a + b for a, b in zip(left, vals)]
        ax.set_xlabel("Hours")
        ax.invert_yaxis()
        ax.legend(loc="lower right")
        st.pyplot(fig)
        st.dataframe(pd.DataFrame(rows).rename(columns={"remaining_h": "hours remaining"}), hide_index=True)

        if compare and len(st.session_state.results) == 2:
            st.subheader("Greedy vs Optimized (from the last 'Generate plan')")
            res = st.session_state.results
            st.dataframe(pd.DataFrame([{"scheduler": n, "blocks scheduled": sum(r.allocation.values()),
                                        "uncovered hours": sum(r.uncovered_hours.values()),
                                        "value covered": r.value_total, "busiest day (blocks)": r.max_load,
                                        "solver": r.status} for n, r in res.items()]), hide_index=True)
            st.dataframe(pd.DataFrame({n: r.uncovered_hours for n, r in res.items()}).rename_axis("uncovered h"))
        elif compare:
            st.caption("Press 'Generate plan' with the compare toggle on to see both schedulers.")

    # ---- ML section: shown even before a plan exists
    st.divider()
    st.subheader("ML model: chance of finishing a session")
    st.warning("The model is trained on SYNTHETIC (simulated) data. It is not real student history. "
               "Real done/missed data from the Track tab can replace it later.")
    m = st.session_state.metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", f"{m['accuracy']:.1%}")
    c2.metric("Baseline (always guess common class)", f"{m['baseline_accuracy']:.1%}")
    c3.metric("Precision / Recall", f"{m['precision']:.2f} / {m['recall']:.2f}")
    c4.metric("Train / test rows", f"{m['n_train']} / {m['n_test']}")
    st.caption("Logistic regression (scikit-learn), 75% train / 25% test split. "
               "In the planner each block's value is multiplied by this chance, so the solver "
               "prefers days where you are likely to finish. Toggle it in the sidebar.")
    left, right = st.columns(2)
    left.dataframe(st.session_state.model.coefficients(), hide_index=True)
    hours = [h / 2 for h in range(16, 47)]
    fig2, ax2 = plt.subplots(figsize=(5, 3))
    for diff in (1, 3, 5):
        ax2.plot(hours, st.session_state.model.probability_many([(h, 2, diff, 5) for h in hours]),
                 label=f"difficulty {diff}")
    ax2.set_xlabel("Start hour")
    ax2.set_ylabel("Chance of finishing")
    ax2.set_title("Model output: 1 h session, 5 h study day")
    ax2.legend()
    right.pyplot(fig2)
