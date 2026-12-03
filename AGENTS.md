# AGENTS.md

This file provides guidance to agents when working with code in this repository.

Flask backend ([`app.py`](app.py)) + vanilla JS frontend (`static/app.js`, no build step, no framework) driving a local Ollama. UI text, comments and error messages are in French: keep that language.

## Commands
- Run: `python app.py` (127.0.0.1:5000, `debug=False`: **no auto-reload**, restart after every Python change; a stale server on :5000 silently serves old code — check the owner of the port before testing).
- No test suite, linter or formatter exists. Validate with `node --check static/app.js` and `python -m py_compile app.py finetune.py`.
- To test the API without touching the user's server: `app.test_client()` (it still hits the real Ollama and writes `data/projects.json`; delete test projects/models afterwards).
- Fine-tuning deps are separate: `requirements-finetune.txt` (Unsloth; needs a GPU usable by PyTorch). Versions are pinned exactly in both requirements files.

## Non-obvious behavior
- "Entraîner" does NOT train weights: it calls Ollama `/api/create` (`from` + `system` + `messages` + `parameters`) to build a model named after the project. Real LoRA training is the separate Unsloth path (`finetune.py`, model `<projet>-lora`).
- Project name == Ollama model name, so `PROJECT_RE` (lowercase only) and `MODEL_RE` must stay compatible with Ollama naming. Unsloth uses a Hugging Face id (`HF_MODEL_RE`), never an Ollama model.
- `finetune.py` is run as a subprocess with `sys.executable`; `gpu_info()` also probes `torch.cuda` through `sys.executable` (cached 30 s). Run the app from the Python env that has ROCm/CUDA PyTorch + Unsloth, otherwise the UI reports "no GPU". Do not detect the GPU via `nvidia-smi` (AMD must work).
- Only one fine-tuning job at a time: global `_job` dict in `app.py`; its result (`lora_model`) is persisted lazily, when `job_returncode()` is polled by `/api/finetune/status`.
- `finetune.py` must import `unsloth` before `trl`/`transformers`/`datasets`.
- `/api/chat` streams `text/plain`; an Ollama error mid-stream is logged and the stream just ends (client cannot see it). Chat history is kept per model client-side (`histories`).
- `save_project` (PUT) must preserve server-owned fields (`trained`, `lora_model`) — the client never sends them.
- All `projects.json` read-modify-write goes through `_lock` + atomic `save_projects()`; keep that pattern.

## Conventions
- Errors: raise `ApiError(message_fr, status)`; never return `str(exception)` to the client (security rule). Log details server-side with `log`.
- Validate every input with `_text` / `_number` / the regexes; clamp numeric ranges.
- Frontend: build DOM with `textContent`/`replaceChildren` — never `innerHTML`. CSP is `default-src 'self'`: no inline scripts, styles or external assets.
- Wrap button handlers in `guard(btn, fn)` (disables the button, shows errors via `status()`).
- Network: bind to `127.0.0.1` only; every `requests` call needs a timeout tuple.
- `.gitignore` excludes `data/` (user datasets, logs, GGUF outputs under `data/finetune/`); never commit it. The file-write tool refuses to edit `.gitignore` — use a shell command.
