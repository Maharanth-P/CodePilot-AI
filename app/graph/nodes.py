import re
from app.config import MAX_HISTORY_CHARS
from app.llm import ask_llm
from app.graph.state import AgentState

VALID_TASKS = ("generate", "debug", "review", "explain")

def history_for_prompt(state: AgentState) -> str:
    history = state.get("history", "")
    if not history:
        return "(No previous conversation.)"
    return history[-MAX_HISTORY_CHARS:]

def normalize_task(raw: str, request: str) -> str:
    """Normalize model output; use simple keyword fallback if needed."""
    cleaned = raw.strip().lower().replace("`", "").strip(" .:\n\t")
    first_line = cleaned.splitlines()[0] if cleaned else ""

    if first_line in VALID_TASKS:
        return first_line

    for task in VALID_TASKS:
        if re.search(rf"\b{task}\b", cleaned):
            return task

    # Conservative fallback if the classifier returns malformed output.
    text = request.lower()
    if any(word in text for word in ("traceback", "exception", "error", "debug", "fix this", "bug")):
        return "debug"
    if any(word in text for word in ("review", "optimize", "complexity", "code quality")):
        return "review"
    if any(word in text for word in ("explain", "what does", "how does", "walk me through")):
        return "explain"
    return "generate"

def classify_task(state: AgentState) -> dict:
    request = state["user_request"]
    prompt = f"""
Classify the latest programming request into exactly one category:
generate, debug, review, explain.

Definitions:
- generate: create new code from requirements.
- debug: diagnose or fix broken code, an error, or unexpected behavior.
- review: assess existing code quality, performance, security, or maintainability.
- explain: teach or describe what existing code does.

Previous conversation (context only):
{history_for_prompt(state)}

Latest user request:
{request}

Return exactly one lowercase word from this list:
generate
debug
review
explain
"""
    raw = ask_llm(
        "You are a precise programming-task classifier. Follow the output format exactly.",
        prompt,
    )
    return {"task": normalize_task(raw, request)}

def generate_code(state: AgentState) -> dict:
    prompt = f"""
Previous conversation:
{history_for_prompt(state)}

Latest request:
{state['user_request']}

Create a complete, practical solution. State assumptions when requirements are
unclear. Prefer readable Python, include necessary imports, handle relevant edge
cases, and explain how to run or use the solution. Put code in fenced code blocks.
Do not claim that code was executed or tested.
"""
    result = ask_llm("You are a senior Python software engineer.", prompt)
    return {"result": result}

def debug_code(state: AgentState) -> dict:
    prompt = f"""
Previous conversation:
{history_for_prompt(state)}

Latest request, including any supplied code or error:
{state['user_request']}

Identify the likely root cause. Explain why it happens, provide corrected code
when enough information is available, and describe the changes. If the input
does not include enough code or error context, state what is missing instead of
inventing it. Do not claim that code was executed.
"""
    result = ask_llm("You are an expert Python debugger.", prompt)
    return {"result": result}

def review_code(state: AgentState) -> dict:
    prompt = f"""
Previous conversation:
{history_for_prompt(state)}

Code or request to review:
{state['user_request']}

Review correctness, edge cases, readability, maintainability, and performance.
Mention security concerns when relevant. Distinguish definite bugs from
suggestions. Discuss time/space complexity only when it can be justified.
Provide an improved version when useful. Do not claim that code was executed.
"""
    result = ask_llm("You are a careful senior software engineer performing code review.", prompt)
    return {"result": result}

def explain_code(state: AgentState) -> dict:
    prompt = f"""
Previous conversation:
{history_for_prompt(state)}

Code or concept to explain:
{state['user_request']}

Explain the overall purpose, important statements, functions and variables,
execution flow, and relevant complexity. Define unfamiliar concepts clearly.
If code is missing, ask for it rather than inventing code.
"""
    result = ask_llm("You are a patient programming instructor.", prompt)
    return {"result": result}

def route_task(state: AgentState) -> str:
    task = state.get("task", "generate")
    return task if task in VALID_TASKS else "generate"

def save_turn(state: AgentState) -> dict:
    previous = state.get("history", "")
    entry = (
        f"\nUser: {state.get('user_request', '')}\n"
        f"CodePilot ({state.get('task', 'unknown')}): {state.get('result', '')}\n"
    )
    updated = (previous + entry)[-MAX_HISTORY_CHARS:]
    return {"history": updated}
