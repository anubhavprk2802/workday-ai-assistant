"""Deterministic fallback planner and lightweight adaptive analysis."""

import re
from collections import Counter
from datetime import date, datetime, time, timedelta
from typing import Any

from models import CalendarBlock, PlanItem, PlanResult, Task


PRIORITY_SCORE = {"High": 0, "Medium": 1, "Low": 2}


def generate_daily_plan(
    plan_date: date,
    tasks: list[Task],
    blocks: list[CalendarBlock],
    workday_start: time,
    workday_end: time,
    duration_overrides: dict[int, int] | None = None,
    allow_overtime: bool = False,
) -> PlanResult:
    """Fill free workday gaps; optionally continue after the workday."""
    day_start = datetime.combine(plan_date, workday_start)
    day_end = datetime.combine(plan_date, workday_end)
    if day_end <= day_start:
        raise ValueError("Workday end must be after workday start.")

    relevant_blocks = _clip_and_merge_blocks(blocks, day_start, day_end)
    gaps = _find_gaps(relevant_blocks, day_start, day_end)
    pending_tasks = [task for task in tasks if task.status == "Pending"]
    ordered_tasks = sorted(
        pending_tasks,
        key=lambda task: (
            PRIORITY_SCORE[task.priority],
            task.due_date,
            task.estimated_minutes,
            task.id or 0,
        ),
    )

    plan_items: list[PlanItem] = []
    unscheduled: list[Task] = []
    mutable_gaps = list(gaps)
    unscheduled_minutes: dict[int, int] = {}
    overtime_cursor = day_end
    after_hours_blocks = sorted(
        [
            (block.start_time, block.end_time)
            for block in blocks
            if block.end_time > day_end
        ],
        key=lambda interval: interval[0],
    )

    duration_overrides = duration_overrides or {}
    for task in ordered_tasks:
        planned_minutes = duration_overrides.get(
            task.id or 0, task.estimated_minutes
        )
        remaining = planned_minutes

        while remaining > 0 and mutable_gaps:
            start, gap_end = mutable_gaps[0]
            gap_minutes = int((gap_end - start).total_seconds() // 60)
            allocated = min(remaining, gap_minutes)
            task_end = start + timedelta(minutes=allocated)
            plan_items.append(
                PlanItem(
                    task_id=task.id or 0,
                    title=task.title,
                    start_time=start,
                    end_time=task_end,
                    priority=task.priority,
                    sensitive=task.sensitive,
                )
            )
            remaining -= allocated
            if task_end >= gap_end:
                mutable_gaps.pop(0)
            else:
                mutable_gaps[0] = (task_end, gap_end)

        while remaining > 0 and allow_overtime:
            overtime_cursor = _advance_past_occupied(
                overtime_cursor, after_hours_blocks
            )
            next_block = next(
                (
                    interval
                    for interval in after_hours_blocks
                    if interval[0] > overtime_cursor
                ),
                None,
            )
            available = (
                int((next_block[0] - overtime_cursor).total_seconds() // 60)
                if next_block
                else remaining
            )
            if available <= 0:
                overtime_cursor = (
                    next_block[1] if next_block else overtime_cursor
                )
                continue
            allocated = min(remaining, available)
            task_end = overtime_cursor + timedelta(minutes=allocated)
            plan_items.append(
                PlanItem(
                    task_id=task.id or 0,
                    title=task.title,
                    start_time=overtime_cursor,
                    end_time=task_end,
                    priority=task.priority,
                    sensitive=task.sensitive,
                    overtime=True,
                )
            )
            overtime_cursor = task_end
            remaining -= allocated

        if remaining > 0:
            unscheduled.append(task)
            unscheduled_minutes[task.id or 0] = remaining

    meeting_intervals = _clip_and_merge_blocks(
        [block for block in blocks if block.block_type == "Meeting"],
        day_start,
        day_end,
    )
    meeting_minutes = sum(
        int((end - start).total_seconds() // 60)
        for start, end in meeting_intervals
    )
    workday_minutes = int((day_end - day_start).total_seconds() // 60)
    # Dashboard capacity is based on entered estimates, never estimates plus
    # workday capacity. Non-meeting blocks still remain unavailable for actual
    # scheduling, but the requested focus KPI is capacity minus meetings.
    focus_minutes = max(0, workday_minutes - meeting_minutes)
    task_minutes = sum(task.estimated_minutes for task in pending_tasks)

    return PlanResult(
        plan_date=plan_date,
        items=sorted(plan_items, key=lambda item: item.start_time),
        unscheduled_tasks=unscheduled,
        meeting_minutes=meeting_minutes,
        task_effort_minutes=task_minutes,
        available_focus_minutes=focus_minutes,
        unscheduled_minutes=unscheduled_minutes,
        workday_capacity_minutes=workday_minutes,
    )


def recommendation_summary(result: PlanResult) -> str:
    if not result.items and result.task_effort_minutes == 0:
        return "No pending tasks. The day is clear."
    if result.is_overloaded:
        return (
            f"Workload exceeds available focus time by "
            f"{result.overload_minutes} minutes. "
            "Defer lower-priority work or move a flexible calendar block."
        )
    if result.unscheduled_tasks:
        return (
            "Total effort fits, but some tasks do not fit into any single open gap. "
            "Split a large task or create a longer focus block."
        )
    return "The pending workload fits within the available focus time."


CATEGORY_KEYWORDS = {
    "Documentation": {"document", "documentation", "docs", "write", "writing"},
    "Development": {
        "code", "coding", "develop", "development", "feature", "bug", "test"
    },
    "Communication": {
        "email", "message", "review", "feedback", "proposal", "report"
    },
    "Planning": {"plan", "planning", "roadmap", "strategy", "research"},
    "Administration": {"admin", "expense", "invoice", "timesheet", "schedule"},
}
STOP_WORDS = {
    "a", "an", "and", "for", "in", "of", "on", "the", "to", "with"
}


def infer_task_category(title: str) -> str:
    tokens = _title_tokens(title)
    for category, keywords in CATEGORY_KEYWORDS.items():
        if tokens & keywords:
            return category
    return "General"


def analyze_historical_patterns(
    current_tasks: list[Task],
    historical_tasks: list[Task],
    historical_plan_items: list[dict[str, Any]],
    plan_date: date,
) -> tuple[list[str], dict[int, int]]:
    """Return human-readable insights and conservative duration adjustments."""
    insights: list[str] = []
    overrides: dict[int, int] = {}

    for task in current_tasks:
        similar = [
            candidate
            for candidate in historical_tasks
            if candidate.id != task.id and _tasks_are_similar(task, candidate)
        ]
        completed = [
            candidate
            for candidate in similar
            if candidate.status == "Done"
            and (candidate.actual_minutes or candidate.planned_minutes)
        ]
        if completed:
            average = round(
                sum(
                    candidate.actual_minutes
                    or candidate.planned_minutes
                    or candidate.estimated_minutes
                    for candidate in completed
                )
                / len(completed)
            )
            if average > task.estimated_minutes * 1.15:
                adjusted = max(task.estimated_minutes, average)
                overrides[task.id or 0] = adjusted
                insights.append(
                    f'You estimated {task.estimated_minutes} minutes for '
                    f'"{task.title}", but similar tasks took around {average} '
                    "minutes in the past. Consider blocking extra time."
                )

        similar_ids = {candidate.id for candidate in completed}
        windows = [
            _time_window(datetime.fromisoformat(item["start_time"]).hour)
            for item in historical_plan_items
            if item.get("task_id") in similar_ids and item.get("start_time")
        ]
        if len(windows) >= 2:
            window, count = Counter(windows).most_common(1)[0]
            if count / len(windows) >= 0.6:
                insights.append(
                    f'Similar work to "{task.title}" was usually planned in '
                    f"the {window}."
                )

        due_similar = [
            candidate
            for candidate in similar
            if candidate.due_date < plan_date
        ]
        incomplete = [
            candidate for candidate in due_similar
            if candidate.status == "Pending"
        ]
        if (
            len(due_similar) >= 2
            and len(incomplete) / len(due_similar) >= 0.5
        ):
            insights.append(
                f'Similar tasks to "{task.title}" often remained incomplete. '
                "Consider a smaller scope or an earlier focus block."
            )

    if not insights:
        insights.append(
            "Not enough similar completed work exists yet for a personalized "
            "adjustment."
        )
    return _deduplicate(insights)[:6], overrides


def _tasks_are_similar(first: Task, second: Task) -> bool:
    overlap = _title_tokens(first.title) & _title_tokens(second.title)
    first_category = first.task_category or infer_task_category(first.title)
    second_category = second.task_category or infer_task_category(second.title)
    category_match = (
        first_category != "General" and first_category == second_category
    )
    return bool(overlap) or category_match


def _title_tokens(title: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", title.lower())
        if len(token) > 2 and token not in STOP_WORDS
    }


def _time_window(hour: int) -> str:
    if hour < 12:
        return "morning"
    if hour < 17:
        return "afternoon"
    return "evening"


def _deduplicate(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _clip_and_merge_blocks(
    blocks: list[CalendarBlock], day_start: datetime, day_end: datetime
) -> list[tuple[datetime, datetime]]:
    intervals = sorted(
        (
            (max(block.start_time, day_start), min(block.end_time, day_end))
            for block in blocks
            if block.start_time < day_end and block.end_time > day_start
        ),
        key=lambda interval: interval[0],
    )
    merged: list[tuple[datetime, datetime]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def _find_gaps(
    occupied: list[tuple[datetime, datetime]],
    day_start: datetime,
    day_end: datetime,
) -> list[tuple[datetime, datetime]]:
    gaps: list[tuple[datetime, datetime]] = []
    cursor = day_start
    for start, end in occupied:
        if cursor < start:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < day_end:
        gaps.append((cursor, day_end))
    return gaps


def _overlap_minutes(
    start: datetime, end: datetime, window_start: datetime, window_end: datetime
) -> int:
    overlap = max(
        timedelta(0), min(end, window_end) - max(start, window_start)
    )
    return int(overlap.total_seconds() // 60)


def _advance_past_occupied(
    cursor: datetime,
    occupied: list[tuple[datetime, datetime]],
) -> datetime:
    advanced = cursor
    changed = True
    while changed:
        changed = False
        for start, end in occupied:
            if start <= advanced < end:
                advanced = end
                changed = True
    return advanced
