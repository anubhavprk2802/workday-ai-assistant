"""Domain models for the AI Workday Planner."""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional


@dataclass(frozen=True)
class Task:
    id: Optional[int]
    title: str
    priority: str
    estimated_minutes: int
    due_date: date
    energy_level: str = "Medium"
    sensitive: bool = False
    status: str = "Pending"
    completed_at: Optional[datetime] = None
    actual_minutes: Optional[int] = None
    planned_minutes: Optional[int] = None
    task_category: str = "General"
    plan_date: Optional[date] = None


@dataclass(frozen=True)
class CalendarBlock:
    id: Optional[int]
    title: str
    start_time: datetime
    end_time: datetime
    block_type: str
    sensitive: bool = False
    source: str = "manual"
    external_event_id: Optional[str] = None
    imported_at: Optional[datetime] = None


@dataclass(frozen=True)
class PlanItem:
    task_id: int
    title: str
    start_time: datetime
    end_time: datetime
    priority: str
    sensitive: bool
    overtime: bool = False


@dataclass(frozen=True)
class PlanResult:
    plan_date: date
    items: list[PlanItem]
    unscheduled_tasks: list[Task]
    meeting_minutes: int
    task_effort_minutes: int
    available_focus_minutes: int
    unscheduled_minutes: dict[int, int]
    workday_capacity_minutes: int

    @property
    def is_overloaded(self) -> bool:
        return self.total_demand_minutes > self.workday_capacity_minutes

    @property
    def scheduled_task_minutes(self) -> int:
        return sum(
            max(
                0,
                int((item.end_time - item.start_time).total_seconds() // 60),
            )
            for item in self.items
        )

    @property
    def total_demand_minutes(self) -> int:
        return self.meeting_minutes + self.task_effort_minutes

    @property
    def overload_minutes(self) -> int:
        return max(0, self.total_demand_minutes - self.workday_capacity_minutes)

    @property
    def total_utilized_minutes(self) -> int:
        return self.meeting_minutes + self.scheduled_task_minutes

    @property
    def remaining_capacity_minutes(self) -> int:
        return max(
            0, self.workday_capacity_minutes - self.total_utilized_minutes
        )

    @property
    def utilization_percent(self) -> float:
        if self.workday_capacity_minutes <= 0:
            return 0.0
        return (
            self.total_demand_minutes
            / self.workday_capacity_minutes
            * 100
        )
