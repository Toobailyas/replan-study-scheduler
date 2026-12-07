# RePlan: study schedule optimizer

Local app (no cloud, no login, no paid APIs) that plans study sessions before each final exam.

## Run
```
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
pytest
```

## ML part
`src/predictor.py`: a logistic regression (scikit-learn) predicts the chance you finish a session from
start hour, session length, unit difficulty and hours studied that day. It is trained on
**SYNTHETIC (simulated) data** because there is no real history yet. It uses a 75/25 train/test split and
reports accuracy, precision, recall and a majority-class baseline in the Dashboard.
In the planner, each block's value is multiplied by this chance (sidebar toggle), and the Timetable shows a
"Done chance" per session. Replace the synthetic data with Track history later by passing a real DataFrame to `train()`.

## How it works
- Each unit needs `ceil(est_hours * 2)` blocks of 30 minutes.
- `unit_priority = credit_hours * unit_exam_share * (difficulty / 3) * urgency`,
  `unit_exam_share = phase_share / units in that phase`, `urgency = 1 / max(days_until_exam, 1)`.
- **OptimizedScheduler (CP-SAT):** variable `x[unit, day]` = blocks that day (only created for days before the exam,
  max 4). Constraints: blocks per day <= free blocks; blocks per unit <= blocks needed. Objective: maximise
  `sum(round(100 * priority / blocks) * x)` minus `3 * max_daily_load`. Time limit 10 s.
- **GreedyScheduler:** highest priority first, earliest days first. Used for comparison.
- **Rescheduler:** done / missed / partial / past sessions are frozen. Unfinished hours go back to the unit
  and the rest of the plan is rebuilt from today. A before/after diff is shown.
- If time is not enough, the plan still works and a warning lists uncovered hours per course.
- Exam day: the exam time + 30 minutes is blocked; other courses can be studied afterwards.
- Past planned sessions that were never marked count as not done.
- Edits and sessions are saved in `data/state.json` (delete it to reset).
- The .ics UID is `unit-date-starttime@replan.local`, so re-importing updates unchanged sessions.
  A session that moves after rescheduling gets a new UID, so delete the old calendar first if you want a clean import.
