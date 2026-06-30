"""Shared formatting helpers."""

from datetime import date, time


def format_minutes(minutes: int) -> str:
    hours, remainder = divmod(max(0, minutes), 60)
    if hours and remainder:
        return f"{hours}h {remainder}m"
    if hours:
        return f"{hours}h"
    return f"{remainder}m"


def format_hours(minutes: int) -> str:
    return f"{max(0, minutes) / 60:.1f} h"


def is_workday(day: date) -> bool:
    return day.weekday() < 5


def parse_time(value: str, fallback: time) -> time:
    try:
        return time.fromisoformat(value)
    except (TypeError, ValueError):
        return fallback
