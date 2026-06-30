"""SQLite persistence layer."""

import json
import shutil
import sqlite3
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

from models import CalendarBlock, PlanResult, Task
from utils import is_workday


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "ai_workday_planner.db"
LEGACY_DB_PATH = PROJECT_ROOT / "workday_planner.db"
DB_PATH = DEFAULT_DB_PATH


def _prepare_storage() -> None:
    path = Path(DB_PATH).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if (
        path == DEFAULT_DB_PATH.resolve()
        and not path.exists()
        and LEGACY_DB_PATH.exists()
    ):
        shutil.copy2(LEGACY_DB_PATH, path)


def _connect() -> sqlite3.Connection:
    _prepare_storage()
    connection = sqlite3.connect(Path(DB_PATH).resolve())
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db() -> None:
    with _connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                priority TEXT NOT NULL CHECK(priority IN ('High', 'Medium', 'Low')),
                estimated_minutes INTEGER NOT NULL CHECK(estimated_minutes > 0),
                due_date TEXT NOT NULL,
                energy_level TEXT NOT NULL DEFAULT 'Medium'
                    CHECK(energy_level IN ('High', 'Medium', 'Low')),
                sensitive INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'Pending'
                    CHECK(status IN ('Pending', 'Done')),
                completed_at TEXT,
                actual_minutes INTEGER,
                planned_minutes INTEGER,
                task_category TEXT NOT NULL DEFAULT 'General',
                plan_date TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS calendar_blocks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT NOT NULL,
                block_type TEXT NOT NULL
                    CHECK(block_type IN ('Meeting', 'Focus', 'Break', 'Personal')),
                sensitive INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL DEFAULT 'manual',
                external_event_id TEXT,
                imported_at TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                CHECK(end_time > start_time)
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS daily_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plan_date TEXT NOT NULL,
                plan_json TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        defaults = {
            "ai_provider": "Ollama Local Model",
            "ollama_base_url": "",
            "ollama_model": "",
            "openai_api_key": "",
            "openai_model": "",
            "anthropic_api_key": "",
            "anthropic_model": "",
            "workday_start": "09:00",
            "workday_end": "17:00",
            "allow_overtime": "false",
            "graph_tenant_id": "",
            "graph_client_id": "",
            "graph_client_secret": "",
            "graph_redirect_uri": "http://localhost:8501",
            "graph_calendar_user_email": "",
            "graph_scope": "Calendars.Read",
        }
        connection.executemany(
            "INSERT OR IGNORE INTO settings(key, value) VALUES (?, ?)",
            defaults.items(),
        )
        env_migration = connection.execute(
            """
            SELECT value FROM settings
            WHERE key = 'provider_env_priority_migration'
            """
        ).fetchone()
        if not env_migration:
            connection.executemany(
                """
                UPDATE settings SET value = ''
                WHERE key = ? AND value = ?
                """,
                [
                    ("ollama_base_url", "http://localhost:11434"),
                    ("ollama_model", "mistral"),
                    ("openai_model", "gpt-4o-mini"),
                    (
                        "anthropic_model",
                        "claude-3-5-haiku-latest",
                    ),
                ],
            )
            connection.execute(
                """
                INSERT INTO settings(key, value)
                VALUES ('provider_env_priority_migration', 'done')
                """
            )
        _ensure_column(
            connection,
            "tasks",
            "energy_level",
            "TEXT NOT NULL DEFAULT 'Medium'",
        )
        _ensure_column(
            connection,
            "calendar_blocks",
            "sensitive",
            "INTEGER NOT NULL DEFAULT 0",
        )
        _ensure_column(connection, "tasks", "completed_at", "TEXT")
        _ensure_column(connection, "tasks", "actual_minutes", "INTEGER")
        _ensure_column(connection, "tasks", "planned_minutes", "INTEGER")
        _ensure_column(
            connection,
            "tasks",
            "task_category",
            "TEXT NOT NULL DEFAULT 'General'",
        )
        _ensure_column(connection, "tasks", "plan_date", "TEXT")
        _ensure_column(
            connection,
            "calendar_blocks",
            "source",
            "TEXT NOT NULL DEFAULT 'manual'",
        )
        _ensure_column(
            connection, "calendar_blocks", "external_event_id", "TEXT"
        )
        _ensure_column(
            connection, "calendar_blocks", "imported_at", "TEXT"
        )
        connection.execute(
            """
            UPDATE settings
            SET value = 'Ollama Local Model'
            WHERE key = 'ai_provider'
              AND value = 'Rule-based Local Planner'
            """
        )


def add_task(task: Task) -> int:
    with _connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO tasks
                (title, priority, estimated_minutes, due_date, energy_level,
                 sensitive, status, completed_at, actual_minutes,
                 planned_minutes, task_category, plan_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task.title,
                task.priority,
                task.estimated_minutes,
                task.due_date.isoformat(),
                task.energy_level,
                int(task.sensitive),
                task.status,
                (
                    (task.completed_at or datetime.now()).isoformat(
                        timespec="seconds"
                    )
                    if task.status == "Done"
                    else None
                ),
                (
                    task.actual_minutes or task.estimated_minutes
                    if task.status == "Done"
                    else task.actual_minutes
                ),
                task.planned_minutes,
                task.task_category,
                task.plan_date.isoformat() if task.plan_date else None,
            ),
        )
        return int(cursor.lastrowid)


def get_tasks(status: str | None = None) -> list[Task]:
    query = "SELECT * FROM tasks"
    params: tuple[Any, ...] = ()
    if status:
        query += " WHERE status = ?"
        params = (status,)
    query += " ORDER BY due_date, id"
    with _connect() as connection:
        rows = connection.execute(query, params).fetchall()
    return [_row_to_task(row) for row in rows]


def get_plannable_tasks(
    day: date, include_overdue: bool = False
) -> list[Task]:
    tasks = get_tasks_due_on(day)
    if include_overdue:
        tasks = get_overdue_pending_tasks(day) + tasks
    return sorted(tasks, key=lambda task: (task.due_date, task.id or 0))


def get_tasks_due_on(day: date) -> list[Task]:
    """Return pending tasks due exactly on ``day``."""
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM tasks
            WHERE status = 'Pending' AND due_date = ?
            ORDER BY due_date, id
            """,
            (day.isoformat(),),
        ).fetchall()
    return [_row_to_task(row) for row in rows]


def get_overdue_pending_tasks(day: date) -> list[Task]:
    """Return pending tasks due before ``day``."""
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM tasks
            WHERE status = 'Pending' AND due_date < ?
            ORDER BY due_date, id
            """,
            (day.isoformat(),),
        ).fetchall()
    return [_row_to_task(row) for row in rows]


def get_future_tasks_after(day: date) -> list[Task]:
    """Return pending tasks due after ``day``."""
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM tasks
            WHERE status = 'Pending' AND due_date > ?
            ORDER BY due_date, id
            """,
            (day.isoformat(),),
        ).fetchall()
    return [_row_to_task(row) for row in rows]


def delete_tasks_for_date(day: date) -> int:
    """Delete only tasks whose due date exactly matches ``day``."""
    with _connect() as connection:
        cursor = connection.execute(
            "DELETE FROM tasks WHERE due_date = ?",
            (day.isoformat(),),
        )
        return max(0, cursor.rowcount)


def delete_calendar_blocks_for_date(day: date) -> int:
    """Delete only calendar blocks that start on ``day``."""
    with _connect() as connection:
        cursor = connection.execute(
            "DELETE FROM calendar_blocks WHERE date(start_time) = ?",
            (day.isoformat(),),
        )
        return max(0, cursor.rowcount)


def delete_daily_plans_for_date(day: date) -> int:
    """Delete generated plans for one date without changing settings."""
    with _connect() as connection:
        cursor = connection.execute(
            "DELETE FROM daily_plans WHERE plan_date = ?",
            (day.isoformat(),),
        )
        return max(0, cursor.rowcount)


def complete_task(task_id: int, actual_minutes: int) -> None:
    with _connect() as connection:
        connection.execute(
            """
            UPDATE tasks
            SET status = 'Done',
                completed_at = CURRENT_TIMESTAMP,
                actual_minutes = ?
            WHERE id = ?
            """,
            (actual_minutes, task_id),
        )


def add_calendar_block(block: CalendarBlock) -> int:
    with _connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO calendar_blocks
                (title, start_time, end_time, block_type, sensitive, source,
                 external_event_id, imported_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                block.title,
                block.start_time.isoformat(timespec="minutes"),
                block.end_time.isoformat(timespec="minutes"),
                block.block_type,
                int(block.sensitive),
                block.source,
                block.external_event_id,
                (
                    block.imported_at.isoformat(timespec="seconds")
                    if block.imported_at
                    else None
                ),
            ),
        )
        return int(cursor.lastrowid)


def get_calendar_blocks(day: date | None = None) -> list[CalendarBlock]:
    query = "SELECT * FROM calendar_blocks"
    params: tuple[Any, ...] = ()
    if day:
        query += " WHERE date(start_time) = ?"
        params = (day.isoformat(),)
    query += " ORDER BY start_time"
    with _connect() as connection:
        rows = connection.execute(query, params).fetchall()
    return [
        CalendarBlock(
            id=row["id"],
            title=row["title"],
            start_time=datetime.fromisoformat(row["start_time"]),
            end_time=datetime.fromisoformat(row["end_time"]),
            block_type=row["block_type"],
            sensitive=bool(row["sensitive"]),
            source=row["source"],
            external_event_id=row["external_event_id"],
            imported_at=(
                datetime.fromisoformat(row["imported_at"])
                if row["imported_at"]
                else None
            ),
        )
        for row in rows
    ]


def has_calendar_conflict(start_time: datetime, end_time: datetime) -> bool:
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT 1 FROM calendar_blocks
            WHERE start_time < ? AND end_time > ?
            LIMIT 1
            """,
            (
                end_time.isoformat(timespec="minutes"),
                start_time.isoformat(timespec="minutes"),
            ),
        ).fetchone()
    return row is not None


def import_calendar_blocks(
    day: date,
    blocks: list[CalendarBlock],
    skip_duplicates: bool = True,
    replace_existing: bool = False,
) -> tuple[int, int]:
    """Transactionally import Graph blocks and return (imported, skipped)."""
    imported = 0
    skipped = 0
    with _connect() as connection:
        if replace_existing:
            connection.execute(
                """
                DELETE FROM calendar_blocks
                WHERE source = 'microsoft_graph' AND date(start_time) = ?
                """,
                (day.isoformat(),),
            )
        for block in blocks:
            start_text = block.start_time.isoformat(timespec="minutes")
            end_text = block.end_time.isoformat(timespec="minutes")
            if skip_duplicates:
                duplicate = connection.execute(
                    """
                    SELECT 1 FROM calendar_blocks
                    WHERE title = ? AND start_time = ? AND end_time = ?
                      AND source = 'microsoft_graph'
                    LIMIT 1
                    """,
                    (block.title, start_text, end_text),
                ).fetchone()
                if duplicate:
                    skipped += 1
                    continue
            connection.execute(
                """
                INSERT INTO calendar_blocks
                    (title, start_time, end_time, block_type, sensitive,
                     source, external_event_id, imported_at)
                VALUES (?, ?, ?, 'Meeting', 0, 'microsoft_graph', ?,
                        CURRENT_TIMESTAMP)
                """,
                (
                    block.title,
                    start_text,
                    end_text,
                    block.external_event_id,
                ),
            )
            imported += 1
    return imported, skipped


def get_settings() -> dict[str, str]:
    with _connect() as connection:
        rows = connection.execute("SELECT key, value FROM settings").fetchall()
    return {row["key"]: row["value"] for row in rows}


def set_setting(key: str, value: str) -> None:
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO settings(key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )


def get_database_diagnostics() -> dict[str, Any]:
    with _connect() as connection:
        return {
            "path": str(Path(DB_PATH).resolve()),
            "tasks": connection.execute(
                "SELECT COUNT(*) FROM tasks"
            ).fetchone()[0],
            "calendar_blocks": connection.execute(
                "SELECT COUNT(*) FROM calendar_blocks"
            ).fetchone()[0],
            "daily_plans": connection.execute(
                "SELECT COUNT(*) FROM daily_plans"
            ).fetchone()[0],
        }


def clear_demo_data() -> None:
    """Clear planning/history records while preserving all settings."""
    with _connect() as connection:
        connection.execute("DELETE FROM daily_plans")
        connection.execute("DELETE FROM calendar_blocks")
        connection.execute("DELETE FROM tasks")


def save_daily_plan(result: PlanResult, summary: str) -> int:
    payload = [
        {
            "task_id": item.task_id,
            "title": item.title,
            "start_time": item.start_time.isoformat(timespec="minutes"),
            "end_time": item.end_time.isoformat(timespec="minutes"),
            "priority": item.priority,
            "sensitive": item.sensitive,
            "overtime": item.overtime,
        }
        for item in result.items
    ]
    planned_by_task: dict[int, int] = {}
    for item in result.items:
        planned_by_task[item.task_id] = planned_by_task.get(
            item.task_id, 0
        ) + int((item.end_time - item.start_time).total_seconds() // 60)
    with _connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO daily_plans(plan_date, plan_json, summary)
            VALUES (?, ?, ?)
            """,
            (result.plan_date.isoformat(), json.dumps(payload), summary),
        )
        connection.executemany(
            """
            UPDATE tasks
            SET planned_minutes = ?, plan_date = ?
            WHERE id = ?
            """,
            [
                (
                    planned_minutes,
                    result.plan_date.isoformat(),
                    task_id,
                )
                for task_id, planned_minutes in planned_by_task.items()
            ],
        )
        return int(cursor.lastrowid)


def get_latest_plan(day: date) -> dict[str, Any] | None:
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT * FROM daily_plans
            WHERE plan_date = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """,
            (day.isoformat(),),
        ).fetchone()
    if not row:
        return None
    return {
        "items": json.loads(row["plan_json"]),
        "summary": row["summary"],
        "created_at": row["created_at"],
    }


def get_historical_plan_items(before_date: date) -> list[dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT plan_date, plan_json FROM daily_plans
            WHERE plan_date < ?
            ORDER BY plan_date, id
            """,
            (before_date.isoformat(),),
        ).fetchall()
    items: list[dict[str, Any]] = []
    for row in rows:
        for item in json.loads(row["plan_json"]):
            item["plan_date"] = row["plan_date"]
            items.append(item)
    return items


def get_utilization_history(
    end_date: date,
    workday_start: time,
    workday_end: time,
) -> tuple[list[dict[str, Any]], bool]:
    start_date = date.fromordinal(end_date.toordinal() - 6)
    days = [
        date.fromordinal(start_date.toordinal() + offset)
        for offset in range(7)
    ]
    start_text = start_date.isoformat()
    end_text = end_date.isoformat()

    with _connect() as connection:
        block_rows = connection.execute(
            """
            SELECT * FROM calendar_blocks
            WHERE date(start_time) BETWEEN ? AND ?
            """,
            (start_text, end_text),
        ).fetchall()
        plan_rows = connection.execute(
            """
            SELECT * FROM daily_plans
            WHERE plan_date BETWEEN ? AND ?
            ORDER BY id DESC
            """,
            (start_text, end_text),
        ).fetchall()
        completed_rows = connection.execute(
            """
            SELECT date(completed_at) AS completed_date,
                   COALESCE(actual_minutes, estimated_minutes) AS minutes
            FROM tasks
            WHERE completed_at IS NOT NULL
              AND date(completed_at) BETWEEN ? AND ?
            """,
            (start_text, end_text),
        ).fetchall()
    blocks_by_day: dict[str, list[sqlite3.Row]] = {}
    for row in block_rows:
        key = datetime.fromisoformat(row["start_time"]).date().isoformat()
        blocks_by_day.setdefault(key, []).append(row)

    latest_plan_by_day: dict[str, sqlite3.Row] = {}
    for row in plan_rows:
        latest_plan_by_day.setdefault(row["plan_date"], row)

    completed_by_day: dict[str, int] = {}
    for row in completed_rows:
        completed_by_day[row["completed_date"]] = (
            completed_by_day.get(row["completed_date"], 0) + row["minutes"]
        )

    history: list[dict[str, Any]] = []
    for day in days:
        key = day.isoformat()
        day_start = datetime.combine(day, workday_start)
        day_end = datetime.combine(day, workday_end)
        workday_minutes = (
            max(0, int((day_end - day_start).total_seconds() // 60))
            if is_workday(day)
            else 0
        )
        day_blocks = blocks_by_day.get(key, [])
        meeting_intervals = _merge_intervals(
            [
                (
                    max(datetime.fromisoformat(row["start_time"]), day_start),
                    min(datetime.fromisoformat(row["end_time"]), day_end),
                )
                for row in day_blocks
                if row["block_type"] == "Meeting"
                and datetime.fromisoformat(row["start_time"]) < day_end
                and datetime.fromisoformat(row["end_time"]) > day_start
            ]
        )
        meeting_minutes = sum(
            int((end - start).total_seconds() // 60)
            for start, end in meeting_intervals
        )
        plan_row = latest_plan_by_day.get(key)
        planned_minutes = 0
        if plan_row:
            planned_minutes = sum(
                _overlap_minutes(
                    datetime.fromisoformat(item["start_time"]),
                    datetime.fromisoformat(item["end_time"]),
                    day_start,
                    day_end,
                )
                for item in json.loads(plan_row["plan_json"])
            )
        if is_workday(day):
            available_minutes = max(0, workday_minutes - meeting_minutes)
            scheduled_minutes = min(planned_minutes, available_minutes)
            total_utilized = min(
                workday_minutes, meeting_minutes + scheduled_minutes
            )
            remaining_minutes = max(0, workday_minutes - total_utilized)
        else:
            available_minutes = 0
            scheduled_minutes = planned_minutes
            total_utilized = meeting_minutes + scheduled_minutes
            remaining_minutes = 0
        total_demand = meeting_minutes + planned_minutes
        overload_minutes = max(0, total_demand - workday_minutes)
        day_type = "Workday" if is_workday(day) else "Weekend"
        history.append(
            {
                "Date": day.strftime("%a %m/%d"),
                "Day Type": day_type,
                "Weekend": not is_workday(day),
                "Workday Capacity": round(workday_minutes / 60, 2),
                "Meeting Hours": round(meeting_minutes / 60, 2),
                "Task Effort Hours": round(planned_minutes / 60, 2),
                "Available Focus Hours": round(available_minutes / 60, 2),
                "Scheduled Task Hours": round(scheduled_minutes / 60, 2),
                "Remaining Capacity": round(remaining_minutes / 60, 2),
                "Total Utilized Hours": round(total_utilized / 60, 2),
                "Total Demand Hours": round(total_demand / 60, 2),
                "Overload Hours": round(overload_minutes / 60, 2),
                "Utilization %": round(
                    total_demand / workday_minutes * 100, 1
                )
                if workday_minutes
                else 0.0,
                "Completed Task Hours": round(
                    completed_by_day.get(key, 0) / 60, 2
                ),
            }
        )

    has_history = bool(
        block_rows
        or plan_rows
        or completed_rows
    )
    return history, has_history


def _row_to_task(row: sqlite3.Row) -> Task:
    return Task(
        id=row["id"],
        title=row["title"],
        priority=row["priority"],
        estimated_minutes=row["estimated_minutes"],
        due_date=date.fromisoformat(row["due_date"]),
        energy_level=row["energy_level"],
        sensitive=bool(row["sensitive"]),
        status=row["status"],
        completed_at=(
            datetime.fromisoformat(row["completed_at"])
            if row["completed_at"]
            else None
        ),
        actual_minutes=row["actual_minutes"],
        planned_minutes=row["planned_minutes"],
        task_category=row["task_category"],
        plan_date=(
            date.fromisoformat(row["plan_date"]) if row["plan_date"] else None
        ),
    )


def _ensure_column(
    connection: sqlite3.Connection,
    table: str,
    column: str,
    definition: str,
) -> None:
    columns = {
        row["name"] for row in connection.execute(f"PRAGMA table_info({table})")
    }
    if column not in columns:
        connection.execute(
            f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
        )


def _overlap_minutes(
    start: datetime,
    end: datetime,
    window_start: datetime,
    window_end: datetime,
) -> int:
    overlap_start = max(start, window_start)
    overlap_end = min(end, window_end)
    return max(0, int((overlap_end - overlap_start).total_seconds() // 60))


def _merge_intervals(
    intervals: list[tuple[datetime, datetime]],
) -> list[tuple[datetime, datetime]]:
    merged: list[tuple[datetime, datetime]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged
