"""Microsoft Graph calendar integration using app-only credentials."""

from datetime import date, datetime, time, timezone
from typing import Any
from urllib.parse import quote

import msal
import requests

from models import CalendarBlock


GRAPH_ROOT = "https://graph.microsoft.com/v1.0"


class GraphIntegrationError(RuntimeError):
    """Safe error text for the Streamlit UI."""


def test_graph_connection(settings: dict[str, str]) -> str:
    token = _acquire_token(settings)
    email = _required(settings, "graph_calendar_user_email")
    try:
        response = requests.get(
            f"{GRAPH_ROOT}/users/{quote(email)}/calendar",
            headers={"Authorization": f"Bearer {token}"},
            params={"$select": "id,name"},
            timeout=30,
        )
        response.raise_for_status()
        calendar_name = response.json().get("name", "default calendar")
        return f"Connected to {calendar_name} for {email}."
    except (requests.RequestException, ValueError, TypeError) as error:
        raise GraphIntegrationError(
            "Microsoft Graph connection failed. Verify the app permission, "
            "admin consent, credentials, and calendar user email."
        ) from error


def fetch_graph_meetings(
    settings: dict[str, str],
    planning_date: date,
) -> list[CalendarBlock]:
    token = _acquire_token(settings)
    email = _required(settings, "graph_calendar_user_email")
    local_zone = datetime.now().astimezone().tzinfo or timezone.utc
    window_start = datetime.combine(
        planning_date, time.min, tzinfo=local_zone
    )
    window_end = datetime.combine(
        date.fromordinal(planning_date.toordinal() + 1),
        time.min,
        tzinfo=local_zone,
    )
    url: str | None = (
        f"{GRAPH_ROOT}/users/{quote(email)}/calendar/calendarView"
    )
    params: dict[str, Any] | None = {
        "startDateTime": window_start.isoformat(),
        "endDateTime": window_end.isoformat(),
        "$select": "id,subject,start,end,isCancelled",
        "$top": 250,
    }
    events: list[dict[str, Any]] = []

    try:
        while url:
            response = requests.get(
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Prefer": 'outlook.timezone="UTC"',
                },
                params=params,
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
            events.extend(payload.get("value", []))
            url = payload.get("@odata.nextLink")
            params = None
    except (requests.RequestException, ValueError, TypeError) as error:
        raise GraphIntegrationError(
            "Microsoft Graph meeting import failed. Verify permissions and "
            "the selected mailbox, then try again."
        ) from error

    blocks: list[CalendarBlock] = []
    for event in events:
        if event.get("isCancelled"):
            continue
        try:
            start = _parse_graph_datetime(event["start"])
            end = _parse_graph_datetime(event["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        blocks.append(
            CalendarBlock(
                id=None,
                title=(event.get("subject") or "Outlook meeting").strip(),
                start_time=start,
                end_time=end,
                block_type="Meeting",
                sensitive=False,
                source="microsoft_graph",
                external_event_id=event.get("id"),
            )
        )
    return blocks


def _acquire_token(settings: dict[str, str]) -> str:
    tenant_id = _required(settings, "graph_tenant_id")
    client_id = _required(settings, "graph_client_id")
    client_secret = _required(settings, "graph_client_secret")
    try:
        client = msal.ConfidentialClientApplication(
            client_id=client_id,
            authority=f"https://login.microsoftonline.com/{tenant_id}",
            client_credential=client_secret,
        )
        result = client.acquire_token_for_client(
            scopes=["https://graph.microsoft.com/.default"]
        )
    except Exception as error:
        raise GraphIntegrationError(
            "Microsoft Graph authentication failed. Verify the saved app "
            "credentials."
        ) from error
    token = result.get("access_token")
    if not token:
        raise GraphIntegrationError(
            "Microsoft Graph authentication failed. Verify the saved app "
            "credentials and admin consent."
        )
    return str(token)


def _required(settings: dict[str, str], key: str) -> str:
    value = settings.get(key, "").strip()
    if not value:
        label = key.removeprefix("graph_").replace("_", " ").title()
        raise GraphIntegrationError(f"{label} is required.")
    return value


def _parse_graph_datetime(value: dict[str, str]) -> datetime:
    parsed = datetime.fromisoformat(value["dateTime"].replace("Z", "+00:00"))
    if parsed.tzinfo is None and value.get("timeZone") == "UTC":
        parsed = parsed.replace(tzinfo=timezone.utc)
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone().replace(tzinfo=None)
    return parsed
