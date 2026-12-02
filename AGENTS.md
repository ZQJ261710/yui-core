# Repository Guidelines

## Project Structure

- `brain/` contains the FastAPI backend. Start with `main.py` for PC events, greetings, and chat, or `webui_api.py` for console routes. SQLite storage, model calls, and service management have separate modules.
- `probe_pc/windows_probe.py` reports foreground windows and idle events. `voice_discord/bot.py` handles Discord messages and voice playback. Both clients communicate with the backend over HTTP.
- `webui/index.html` contains the console markup, CSS, and JavaScript. FastAPI serves it directly. `SPEC.md` describes the original v0.1 API and data model.

## Local Development

Use Python 3.11+ and run these PowerShell commands from the repository root.

- On a fresh checkout, use `Copy-Item .env.example .env` and fill in the credentials for the services you intend to use. Discord voice playback requires `ffmpeg` on `PATH`.
- Run `.\start.bat` to create the virtual environment on first launch and open the console at `http://127.0.0.1:8000`. Use the console to manage the probe and bot.
- After editing `requirements.txt`, run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` to refresh the existing environment.
- Commit the active model pointers and web assets under `data/live2d/models/`. Keep source archives, personal data, `.env`, `.venv/`, and local workspace settings out of commits.

## Coding Style

Use four spaces in Python, `snake_case` for modules and functions, and `PascalCase` for classes such as `HeartbeatPayload`. Follow neighboring code for type hints and frontend formatting. The repository has no configured formatter or linter.

## Testing

Run `.\.venv\Scripts\python.exe -m unittest discover -s tests` for the Live2D import and asset-serving tests. With the server running, use `Invoke-RestMethod http://127.0.0.1:8000/health` and confirm `ok` is true. Exercise the changed flow as well. For chat persistence, send a message through the console, reload it, and verify that the exchange reappears.

## Commits and Pull Requests

History uses `feat:` for features and short imperative subjects for documentation, in English or Chinese. Keep each commit focused. Describe the behavior change and verification steps in the PR, link a related issue when available, and include a redacted screenshot for visible console changes.

## Agent Workflow

Prefer relevant skills in `~/.agents/skills`. Start substantial features with `spec-driven-development` and use `planning-and-task-breakdown` for planning. For features that span multiple files, use `incremental-implementation` to split the work into steps you can verify independently. Use `debugging-and-error-recovery` for failures, `code-simplification` for refactors, `frontend-ui-engineering` for UI work, `api-and-interface-design` for APIs, and `documentation-and-adrs` for docs. Verify changed behavior, review with `code-review-and-quality`, and explain important file changes.
