# AI Workday Planner

A local-first Streamlit productivity assistant that combines tasks, calendar
blocks, historical work patterns, and optional AI recommendations into a daily
plan.

> This MVP runs locally on localhost. Data is stored in SQLite on the user's
> machine. External AI is optional and disabled for sensitive items.

## Getting Started

Python 3.10 or newer is recommended.

```powershell
Copy-Item .env.example .env
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, copy the environment template with
`cp .env.example .env`.

Open `http://localhost:8501`. The persistent database is created and migrated
automatically at:

```text
data/ai_workday_planner.db
```

The path is resolved from the application source directory, not the shell's
working directory. Existing data from the legacy `workday_planner.db` file is
copied into the stable location on first use.

## Supported AI Providers

### Ollama local model

1. Install and start [Ollama](https://ollama.com/).
2. Download a model, for example: `ollama pull mistral`.
3. Select **Ollama Local Model** in Settings.
4. Use `http://localhost:11434` and `mistral`, or enter another local URL and
   installed model.

### OpenAI

Select **OpenAI** in Settings, enter an API key, and choose a model. The default
is `gpt-4o-mini`.

### Anthropic

Select **Anthropic** in Settings, enter an API key, and choose a model. The
default is `claude-3-5-haiku-latest`.

API keys are stored only in the local SQLite database, are never logged, and
are not displayed again after saving. A production application should use an
operating-system credential store.

## Using `.env` configuration

Copy the provided template:

```bash
cp .env.example .env
```

Then add provider credentials:

```dotenv
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
```

Models and Ollama connection values can also be configured in `.env`; see
[`.env.example`](.env.example) for all supported variables.

On Windows PowerShell, environment variables can be set for the current
terminal session instead:

```powershell
$env:OPENAI_API_KEY="your_key_here"
$env:ANTHROPIC_API_KEY="your_key_here"
streamlit run app.py
```

Non-empty values saved in Settings take priority over environment variables.
Environment variables take priority over application defaults. Leaving a
secret field blank preserves any value already saved in SQLite; use the
separate clear button to remove a saved secret.

## Privacy and fallback behavior

- Sensitive items are never sent to external providers.
- Ollama is treated as local and may process sensitive items.
- Local rule-based fallback is used only when a provider fails or sensitive
  blocking is triggered.

OpenAI and Anthropic calls are blocked when any task or calendar block in the
selected plan is sensitive.

## Adaptive planning

Completed tasks can record actual time. The planner compares new work with
historical task titles and inferred categories. It can adjust planned duration,
identify a commonly used time window, and flag similar work that often remained
incomplete. This MVP uses simple keyword matching rather than vector search.

The Dashboard also charts meeting, planned, available, and completed hours for
the last seven days.

For the selected/current day, chart values come from current SQLite tasks and
calendar blocks. Earlier days use intentionally saved daily-plan history.

## Data diagnostics and reset

Settings includes database diagnostics showing the resolved file path and
counts for tasks, calendar blocks, and daily plans. **Clear Demo Data / Reset
Data** removes tasks, calendar blocks, plans, and utilization history while
preserving provider settings, API keys, and Microsoft Graph configuration.

## Workday capacity and overtime

The default workday is 9:00 AM to 5:00 PM. Calendar blocks consume time inside
that eight-hour window, and tasks fill only the remaining gaps. Work that does
not fit is shown as unscheduled and contributes to overload.

Enable **Allow overtime planning** in Settings to continue scheduling remaining
work after the configured workday end. Overtime schedule items are clearly
labeled.

## Microsoft Graph calendar setup

This MVP supports app-only Microsoft Graph authentication for importing Outlook
meetings:

1. Register an application in the Azure Portal.
2. Add the Microsoft Graph **Calendars.Read application permission** and grant
   tenant administrator consent.
3. Create a client secret under the app registration.
4. Configure the redirect URI, defaulting to `http://localhost:8501`.
5. Open **Calendar Import** and enter the Tenant ID, Client ID, Client Secret,
   Redirect URI, and Calendar User Email.
6. Save settings, test the connection, select a planning date, and import
   meetings.

The current client-credentials flow requests the registered Graph permissions
through the `.default` token scope. The saved `Calendars.Read` field documents
the required application permission; the redirect URI is retained for future
delegated OAuth support.

> This MVP does not store Microsoft passwords. It uses Microsoft Graph app
> credentials / OAuth configuration.

Imported events are stored as calendar blocks with source `microsoft_graph`.
They appear alongside manually entered blocks and automatically reduce
available planning time. Duplicate imports can be skipped, or prior Graph
imports for the selected date can be replaced.

## Project structure

```text
app.py            Streamlit dashboard, forms, settings, and routing
ai_providers.py   Ollama, OpenAI, and Anthropic integrations
calendar_import.py Microsoft Graph authentication and event retrieval
database.py       SQLite schema, migrations, history, and data access
planner.py        Rule-based fallback and adaptive matching
models.py         Domain data classes
utils.py          Shared formatting helpers
requirements.txt  Python dependencies
README.md         Setup and usage
```

## Roadmap

- Outlook Calendar integration using Microsoft Graph
- Desktop tray/widget app
- Weekly productivity analytics
- Better semantic task similarity
- Team planning insights
