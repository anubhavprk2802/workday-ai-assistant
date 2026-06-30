"""Thin integrations for optional local and external AI providers."""

import json
import logging
import os
from dataclasses import dataclass
from typing import Any

import requests
from anthropic import Anthropic
from dotenv import load_dotenv
from openai import OpenAI

from models import CalendarBlock, Task

load_dotenv()

LOGGER = logging.getLogger(__name__)


SYSTEM_PROMPT = """
You are an enterprise productivity coach and workday planning assistant.

Return only valid JSON. Do not wrap the JSON in markdown.

Required top-level fields:
- recommended_schedule: an array of objects with start_time, end_time, title,
  priority, estimated_duration, rationale, and overtime
- productivity_summary: a concise, context-specific string
- overload_warning: a concise string, or an empty string when not overloaded
- recommendations: an array of concise, context-specific strings
- adaptive_insights: an array of distinct, evidence-based strings

Planning rules:
- Respect calendar blocks as unavailable time.
- Prioritize urgent, high-priority tasks while considering duration and energy.
- Minimize context switching.
- Prefer the largest uninterrupted focus windows for deep work.
- Do not invent tasks.
- Never schedule beyond workday end unless allow_overtime_planning is true.
- Treat workday capacity as fixed.
- Use capacity_metrics exactly: scheduled in-workday task time is capped by
  available focus time, while total demand is meeting time plus all task effort
  and may exceed workday capacity.
- Avoid generic repeated advice. Make recommendations depend on the actual
  tasks, meetings, dates, workload, and history supplied in the payload.
- Every adaptive insight must explicitly reference at least one supplied task
  title, task duration, meeting time, remaining capacity, due date, workload
  metric, or historical record.
- Do not repeat generic lines and do not copy fallback/template insight text.
- Do not invent meetings, tasks, dates, durations, or historical patterns.
- If there is not enough history for a strong historical conclusion, include
  exactly: "No strong historical pattern yet. This insight is based on today’s
  calendar, task effort, and focus windows."
""".strip()


@dataclass(frozen=True)
class ProviderStatus:
    provider_name: str
    model_name: str
    success: bool
    fallback_used: bool
    fallback_reason: str = ""
    technical_error: str = ""


@dataclass(frozen=True)
class AIProviderResult:
    response: dict[str, Any]
    status: ProviderStatus


class AIProviderError(RuntimeError):
    """A safe provider error with secret-free technical metadata."""

    def __init__(self, message: str, technical_error: str = "") -> None:
        super().__init__(message)
        self.technical_error = technical_error


def external_provider_blocked(
    provider: str,
    tasks: list[Task],
    blocks: list[CalendarBlock],
) -> bool:
    return provider in {"OpenAI", "Anthropic"} and (
        any(task.sensitive for task in tasks)
        or any(block.sensitive for block in blocks)
    )


def build_planning_payload(
    plan_date: str,
    tasks: list[Task],
    blocks: list[CalendarBlock],
    workday_start: str,
    workday_end: str,
) -> dict[str, Any]:
    return {
        "plan_date": plan_date,
        "workday": {"start": workday_start, "end": workday_end},
        "tasks": [
            {
                "id": task.id,
                "title": task.title,
                "priority": task.priority,
                "estimated_minutes": task.estimated_minutes,
                "due_date": task.due_date.isoformat(),
                "energy_level": task.energy_level,
                "sensitive": task.sensitive,
                "status": task.status,
            }
            for task in tasks
        ],
        "calendar_blocks": [
            {
                "id": block.id,
                "title": block.title,
                "start_time": block.start_time.isoformat(timespec="minutes"),
                "end_time": block.end_time.isoformat(timespec="minutes"),
                "type": block.block_type,
                "sensitive": block.sensitive,
            }
            for block in blocks
        ],
    }


def call_ollama(
    base_url: str,
    model: str,
    planning_payload: dict[str, Any],
) -> AIProviderResult:
    base_url = (
        base_url.strip()
        or os.getenv("OLLAMA_BASE_URL", "").strip()
        or "http://localhost:11434"
    )
    model = (
        model.strip()
        or os.getenv("OLLAMA_MODEL", "").strip()
        or "mistral"
    )
    LOGGER.info("AI provider called: provider=Ollama model=%s", model)
    try:
        response = requests.post(
            f"{base_url.rstrip('/')}/api/generate",
            json={
                "model": model,
                "system": SYSTEM_PROMPT,
                "prompt": json.dumps(planning_payload),
                "format": "json",
                "stream": False,
            },
            timeout=45,
        )
        response.raise_for_status()
        content = response.json().get("response", "")
        parsed = _validate_response(_parse_json(content))
        LOGGER.info("AI provider succeeded: provider=Ollama model=%s", model)
        return AIProviderResult(
            response=parsed,
            status=ProviderStatus("Ollama", model, True, False),
        )
    except (requests.RequestException, ValueError, TypeError, KeyError) as error:
        technical_error = _safe_technical_error(error)
        LOGGER.warning(
            "AI provider failed: provider=Ollama model=%s error=%s",
            model,
            technical_error,
        )
        raise AIProviderError(
            "Ollama could not generate a plan. Check that Ollama is running "
            "and the configured model is installed.",
            technical_error,
        ) from error


def call_openai(
    api_key: str,
    model: str,
    planning_payload: dict[str, Any],
) -> AIProviderResult:
    api_key = api_key.strip() or os.getenv("OPENAI_API_KEY", "").strip()
    model = (
        model.strip()
        or os.getenv("OPENAI_MODEL", "").strip()
        or "gpt-4o-mini"
    )
    LOGGER.info("AI provider called: provider=OpenAI model=%s", model)
    if not api_key:
        technical_error = "ConfigurationError: missing API key"
        LOGGER.warning(
            "AI provider failed: provider=OpenAI model=%s error=%s",
            model,
            technical_error,
        )
        raise AIProviderError(
            "No OpenAI API key is configured.", technical_error
        )
    try:
        client = OpenAI(api_key=api_key, timeout=45.0)
        # Responses API: keep the call simple and model-compatible.
        # Do not use Chat Completions-only fields such as messages= or
        # response_format=. Some Responses API versions also reject
        # text={"format": {"type": "json_object"}} with HTTP 400, so the
        # system prompt asks for JSON and we parse response.output_text safely.
        response = client.responses.create(
            model=model,
            instructions=SYSTEM_PROMPT,
            input=[
                {
                    "role": "user",
                    "content": (
                        "Create a workday plan from this JSON payload. "
                        "Return valid JSON only.\n\n"
                        + json.dumps(planning_payload, ensure_ascii=False)
                    ),
                }
            ],
            temperature=0.4,
        )
        parsed = _validate_response(_parse_json(response.output_text))
        LOGGER.info("AI provider succeeded: provider=OpenAI model=%s", model)
        return AIProviderResult(
            response=parsed,
            status=ProviderStatus("OpenAI", model, True, False),
        )
    except AIProviderError:
        raise
    except Exception as error:
        technical_error = _safe_technical_error(error)
        LOGGER.warning(
            "AI provider failed: provider=OpenAI model=%s error=%s",
            model,
            technical_error,
        )
        raise AIProviderError(
            "OpenAI could not generate a plan. Check the API key, model, and "
            "network connection.",
            technical_error,
        ) from error


def call_anthropic(
    api_key: str,
    model: str,
    planning_payload: dict[str, Any],
) -> AIProviderResult:
    api_key = api_key.strip() or os.getenv("ANTHROPIC_API_KEY", "").strip()
    model = (
        model.strip()
        or os.getenv("ANTHROPIC_MODEL", "").strip()
        or "claude-3-5-haiku-latest"
    )
    LOGGER.info("AI provider called: provider=Claude model=%s", model)
    if not api_key:
        technical_error = "ConfigurationError: missing API key"
        LOGGER.warning(
            "AI provider failed: provider=Claude model=%s error=%s",
            model,
            technical_error,
        )
        raise AIProviderError(
            "No Anthropic API key is configured.", technical_error
        )
    try:
        client = Anthropic(api_key=api_key, timeout=45.0)
        message = client.messages.create(
            model=model,
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": json.dumps(planning_payload)}
            ],
        )
        content = next(
            block.text for block in message.content
            if getattr(block, "type", "") == "text"
        )
        parsed = _validate_response(_parse_json(content))
        LOGGER.info("AI provider succeeded: provider=Claude model=%s", model)
        return AIProviderResult(
            response=parsed,
            status=ProviderStatus("Anthropic", model, True, False),
        )
    except AIProviderError:
        raise
    except Exception as error:
        technical_error = _safe_technical_error(error)
        LOGGER.warning(
            "AI provider failed: provider=Claude model=%s error=%s",
            model,
            technical_error,
        )
        raise AIProviderError(
            "Anthropic could not generate a plan. Check the API key, model, "
            "and network connection.",
            technical_error,
        ) from error


def _parse_json(content: str) -> dict[str, Any]:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```")
        cleaned = cleaned.removesuffix("```").strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Provider response must be an object.")
    return parsed


def _validate_response(response: dict[str, Any]) -> dict[str, Any]:
    required = {
        "recommended_schedule",
        "productivity_summary",
        "overload_warning",
        "recommendations",
        "adaptive_insights",
    }
    if not required.issubset(response):
        raise ValueError("Provider response is missing required fields.")
    if not isinstance(response["recommended_schedule"], list):
        raise ValueError("recommended_schedule must be an array.")
    if not isinstance(response["recommendations"], list):
        raise ValueError("recommendations must be an array.")
    if not isinstance(response["adaptive_insights"], list):
        raise ValueError("adaptive_insights must be an array.")
    if not isinstance(response["productivity_summary"], str):
        raise ValueError("productivity_summary must be a string.")
    return response


def _safe_technical_error(error: Exception) -> str:
    """Return useful diagnostics without serializing request data or secrets."""
    error_name = type(error).__name__
    status_code = getattr(error, "status_code", None)
    response = getattr(error, "response", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)

    details: list[str] = []
    message = str(error).strip()
    if message:
        details.append(message)

    # OpenAI/Anthropic exceptions often expose a parsed body or response body.
    body = getattr(error, "body", None)
    if body:
        details.append(str(body))
    elif response is not None:
        try:
            details.append(response.text)
        except Exception:
            pass

    # Avoid huge UI/log output.
    detail_text = " | ".join(dict.fromkeys(details))
    if len(detail_text) > 1200:
        detail_text = detail_text[:1200] + "..."

    if status_code is not None:
        return f"{error_name}: HTTP {status_code}" + (
            f" - {detail_text}" if detail_text else ""
        )
    return f"{error_name}" + (f" - {detail_text}" if detail_text else "")
