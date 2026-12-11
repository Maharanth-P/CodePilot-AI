# CodePilot AI

A local, LangGraph-based coding assistant powered by Ollama. Milestone 1 implements
task classification, conditional routing, code generation, debugging, code review,
code explanation, and in-memory conversation checkpointing.

## Requirements

- Windows 10/11
- Python 3.11 (64-bit recommended)
- Ollama for Windows
- A model supported by Ollama (default: `qwen2.5-coder:3b`)

## Setup (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull qwen2.5-coder:3b
```

If PowerShell blocks activation, use:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Make sure the Ollama app is running. Then launch:
```powershell
python -m app.cli
```

## Example prompts

- `Write a Python function that checks whether a string is a palindrome.`
- `Debug this code: print([1, 2, 3][3])`
- `Review this function for performance: def total(xs): ...`
- `Explain this Python function: ...`

## Tests

```powershell
pytest -q
```

These tests validate routing helpers and do not require Ollama.

## Configuration

Copy `.env.example` to `.env`. Change `CODEPILOT_MODEL` to another model already
pulled in Ollama. Do not commit `.env`.

## Architecture

User input -> classify node -> conditional router -> one of generate/debug/review/explain
-> save conversation turn -> END.

LangGraph's `InMemorySaver` preserves state for the same `thread_id` while the
process is running. This milestone does not provide durable memory across restarts.

## Safety and scope

This milestone does not execute generated code, modify arbitrary files, or run
shell commands. Code execution will be added later using a restricted container
with resource limits and no sensitive host mounts.

## Roadmap

1. Agent foundation (this milestone)
2. File tools and structured tool calling
3. Isolated code execution
4. Automated tests and self-correction loop
5. Persistent checkpointing and API
6. UI, deployment, and evaluation
