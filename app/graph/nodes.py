
import json
import re
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    RemoveMessage,
)

from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.prebuilt import ToolNode

from app.config import MAX_HISTORY_CHARS
from app.llm import ask_llm, get_tool_llm, llm
from app.graph.state import AgentState
from app.tools import list_files, read_file, search_code
from app.tools.filesystem import WORKSPACE_ROOT


# --------------------------------------------------
# AVAILABLE TOOLS
# --------------------------------------------------

# write_file is deliberately excluded.
# Only the CLI can write files after user approval.

AVAILABLE_TOOLS = [
    list_files,
    read_file,
    search_code,
]


VALID_TASKS = (
    "generate",
    "debug",
    "review",
    "explain",
)


# --------------------------------------------------
# HISTORY MANAGEMENT
# --------------------------------------------------

def history_for_prompt(state: AgentState) -> str:
    """Return recent conversation history."""

    history = state.get("history", "")

    if not history:
        return "(No previous conversation.)"

    return history[-MAX_HISTORY_CHARS:]


# --------------------------------------------------
# TASK CLASSIFICATION
# --------------------------------------------------

def normalize_task(raw: str, request: str) -> str:
    """Normalize the task returned by the LLM."""

    raw = raw.strip().lower()

    for task in VALID_TASKS:
        if raw == task or raw.startswith(task):
            return task

    request = request.lower()

    if any(word in request for word in [
        "debug",
        "fix",
        "error",
        "bug",
        "exception",
        "traceback",
        "issue",
        "not working",
        "correct the code",
    ]):
        return "debug"

    if any(word in request for word in [
        "review",
        "evaluate",
        "improve",
        "optimize",
        "refactor",
    ]):
        return "review"

    if any(word in request for word in [
        "explain",
        "what is",
        "how does",
        "describe",
        "meaning of",
    ]):
        return "explain"

    return "generate"


def classify_task(state: AgentState) -> dict:
    """Classify the user's programming request."""

    request = state["user_request"]

    system_prompt = """
You are a task classifier for CodePilot AI.

Classify the user's programming request into exactly one category:

generate - Create new code or implement functionality.
debug - Find and fix errors in existing code.
review - Review code and suggest improvements.
explain - Explain code, concepts, or programming topics.

Return only one word:
generate, debug, review, or explain.
"""

    response = ask_llm(system_prompt, request)

    task = normalize_task(response, request)

    return {"task": task}


def route_task(state: AgentState) -> str:
    """Return the classified task."""

    task = state.get("task", "generate")

    if task not in VALID_TASKS:
        return "generate"

    return task


# --------------------------------------------------
# EXISTING CODING TASK HANDLERS
# --------------------------------------------------

def generate_code(state: AgentState) -> dict:
    """Generate code based on the user's request."""

    system_prompt = """
You are CodePilot AI, an expert software developer.

Generate clean, readable, and functional code.

Requirements:
- Follow the user's requirements.
- Include useful comments where necessary.
- Explain important implementation decisions.
- Avoid unnecessary complexity.
"""

    prompt = f"""
Previous conversation:
{history_for_prompt(state)}

User request:
{state["user_request"]}
"""

    result = ask_llm(system_prompt, prompt)

    return {"result": result}


def debug_code(state: AgentState) -> dict:
    """Debug and fix the supplied code."""

    system_prompt = """
You are CodePilot AI, an expert debugging assistant.

Analyze the supplied code and identify errors.

Provide:
1. The identified problem.
2. Why the problem occurs.
3. Corrected code.
4. A brief explanation of the fix.

Do not invent execution results.
"""

    prompt = f"""
Previous conversation:
{history_for_prompt(state)}

User request:
{state["user_request"]}
"""

    result = ask_llm(system_prompt, prompt)

    return {"result": result}


def review_code(state: AgentState) -> dict:
    """Review the supplied code."""

    system_prompt = """
You are CodePilot AI, an experienced software engineer.

Review the user's code for:

- Correctness
- Readability
- Performance
- Security
- Maintainability

Explain issues and suggest improvements.
Provide corrected code when useful.
"""

    prompt = f"""
Previous conversation:
{history_for_prompt(state)}

User request:
{state["user_request"]}
"""

    result = ask_llm(system_prompt, prompt)

    return {"result": result}


def explain_code(state: AgentState) -> dict:
    """Explain programming concepts or code."""

    system_prompt = """
You are CodePilot AI, a patient programming tutor.

Explain concepts in a beginner-friendly manner.

Use:
- Simple language
- Step-by-step explanations
- Examples
- Code snippets when useful
"""

    prompt = f"""
Previous conversation:
{history_for_prompt(state)}

User request:
{state["user_request"]}
"""

    result = ask_llm(system_prompt, prompt)

    return {"result": result}


# --------------------------------------------------
# TOOL MESSAGE PREPARATION
# --------------------------------------------------

def prepare_tool_messages(state: AgentState) -> dict:
    """Prepare messages for a fresh tool-enabled request."""

    system_message = SystemMessage(
        content=(
            "You are CodePilot AI, an intelligent coding assistant. "

            "You can inspect the user's workspace using available tools. "

            "Available tools:\n"
            "1. list_files: List files and directories in the workspace.\n"
            "2. read_file: Read the contents of a workspace file.\n"
            "3. search_code: Search for text, function names, "
            "variables, or code snippets inside workspace files.\n"

            "Use list_files when the user asks about project structure "
            "or file listings. "

            "Use read_file when the user asks to inspect, explain, "
            "summarize, or debug a specific workspace file. "

            "Use search_code when the user asks to find a function, "
            "variable, keyword, or code snippet across workspace files. "

            "For recursive listings, set recursive=true. "

            "When searching the entire workspace, use directory='.' "
            "and recursive=true. "

            "Never claim to have inspected or searched files unless "
            "you actually executed the appropriate tool. "

            "When a search_code tool returns multiple matches, "
            "report every matching file, line number, and matching code line. "

            "Never omit matching results or combine multiple matches "
            "into a single result. "

            "If the search results indicate truncation, explicitly "
            "inform the user that additional matches may exist. "

            "Preserve the exact file paths and line numbers returned "
            "by the search tool. "

            "Do not invent tool results. "
            "Never access files outside the workspace."
        )
    )

    user_message = HumanMessage(
        content=state["user_request"]
    )

    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            system_message,
            user_message,
        ],
        "tools_used": False,
    }


# --------------------------------------------------
# TOOL-CALLING AGENT
# --------------------------------------------------

def call_tool_agent(state: AgentState) -> dict:
    """Call Ollama and handle tool requests or final responses."""

    messages = state.get("messages", [])

    if not messages:
        return {
            "messages": [
                AIMessage(content="No messages available.")
            ]
        }

    last_message = messages[-1]

    # After tool execution, produce a final response.
    if last_message.type == "tool":
        response = llm.invoke(messages)
        return {"messages": [response]}

    tool_llm = get_tool_llm(AVAILABLE_TOOLS)

    response = tool_llm.invoke(messages)

    # Convert JSON tool requests into structured tool calls.
    if not response.tool_calls and isinstance(response.content, str):

        content = response.content.strip()

        content = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            content,
            flags=re.IGNORECASE,
        ).strip()

        try:
            data = json.loads(content)

            if isinstance(data, dict):
                tool_name = data.get("name")

                tool_args = data.get(
                    "arguments",
                    data.get("args", {}),
                )

                available_names = {
                    tool.name for tool in AVAILABLE_TOOLS
                }

                if (
                    tool_name in available_names
                    and isinstance(tool_args, dict)
                ):
                    tool_args = {
                        key: value
                        for key, value in tool_args.items()
                        if value is not None
                    }

                    if tool_name == "list_files":
                        if not tool_args.get("directory"):
                            tool_args["directory"] = "."

                    response = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": tool_name,
                                "args": tool_args,
                                "id": "codepilot_tool_call",
                                "type": "tool_call",
                            }
                        ],
                    )

        except (
            json.JSONDecodeError,
            TypeError,
            AttributeError,
        ):
            pass

    return {"messages": [response]}


# --------------------------------------------------
# TOOL ROUTING
# --------------------------------------------------

def route_tool_call(state: AgentState) -> str:
    """Determine the next graph node."""

    messages = state.get("messages", [])

    if not messages:
        return "continue"

    last_message = messages[-1]

    if getattr(last_message, "tool_calls", None):
        return "tools"

    if state.get("tools_used", False):
        return "tool_done"

    return "continue"


# --------------------------------------------------
# TOOL EXECUTION
# --------------------------------------------------

def execute_tools(state: AgentState) -> dict:
    """Execute tools requested by the LLM."""

    tool_node = ToolNode(AVAILABLE_TOOLS)

    result = tool_node.invoke(state)

    return {
        "messages": result["messages"],
        "tools_used": True,
    }


# --------------------------------------------------
# TOOL RESPONSE
# --------------------------------------------------

def finish_tool_response(state: AgentState) -> dict:
    """Extract the final assistant response."""

    messages = state.get("messages", [])

    if not messages:
        return {
            "result": "No response returned from the tool agent."
        }

    content = messages[-1].content

    if isinstance(content, str):
        result = content.strip()
    else:
        result = str(content).strip()

    return {"result": result}


# --------------------------------------------------
# NORMAL TASK ROUTING
# --------------------------------------------------

def continue_task(state: AgentState) -> dict:
    """Execute the appropriate coding task handler."""

    task = route_task(state)

    handlers = {
        "generate": generate_code,
        "debug": debug_code,
        "review": review_code,
        "explain": explain_code,
    }

    return handlers[task](state)


# --------------------------------------------------
# SAVE CONVERSATION
# --------------------------------------------------

def save_turn(state: AgentState) -> dict:
    """Save the current conversation turn."""

    history = state.get("history", "")

    user_request = state.get(
        "user_request",
        "",
    )

    result = state.get(
        "result",
        "",
    )

    new_history = (
        f"{history}\n"
        f"User: {user_request}\n"
        f"CodePilot: {result}\n"
    )

    return {
        "history": new_history[-MAX_HISTORY_CHARS:]
    }


# --------------------------------------------------
# FILE PROPOSAL GENERATION
# --------------------------------------------------

def prepare_write_proposal(state: AgentState) -> dict:
    """
    Prepare a file proposal without writing to disk.

    Python determines the target filename.
    Existing files are read before generating modifications.
    The CLI handles approval and actual writing.
    """

    user_request = state.get("user_request", "")
    request = user_request.lower()
    previous_result = state.get("result", "")

    file_intent_phrases = (
        "create a file",
        "create file",
        "save as",
        "save it to",
        "save this to",
        "write to a file",
        "write this to",
        "create and save",
        "generate a file",
        "edit ",
        "modify ",
        "update ",
        "fix ",
        "correct ",
        "refactor ",
        "change ",
        "remove ",
        "delete ",
    )

    if not any(
        phrase in request for phrase in file_intent_phrases
    ):
        return {"pending_write": None}

    def proposal_error(message):
        return {
            "pending_write": None,
            "result": (
                previous_result
                + "\n\n"
                + message
                + " No file was written."
            ),
        }

    # --------------------------------------------------
    # STAGE 1: DETERMINE THE TARGET FILE
    # --------------------------------------------------

    is_edit_request = bool(
        re.search(
            r"\b(edit|modify|update|change|fix|refactor|remove|delete)\b",
            request,
        )
    )

    filename_matches = re.findall(
        r"(?<![\w.-])([A-Za-z0-9_-][A-Za-z0-9_.\\/-]*\.[A-Za-z0-9]{1,10})(?![\w.-])",
        user_request,
    )

    filename_matches = list(dict.fromkeys(filename_matches))

    if len(filename_matches) != 1:
        return proposal_error(
            "Please specify exactly one target filename in your request."
        )

    file_path = filename_matches[0].replace("\\", "/")

    # Support workspace/main.py and main.py.
    if file_path.startswith("workspace/"):
        file_path = file_path[len("workspace/"):]

    requested_path = Path(file_path)

    # Reject unsafe paths.
    if (
        requested_path.is_absolute()
        or ".." in requested_path.parts
        or not requested_path.parts
        or ":" in file_path
    ):
        return proposal_error("Unsafe file path.")

    # --------------------------------------------------
    # STAGE 2: VALIDATE THE WORKSPACE PATH
    # --------------------------------------------------

    current = WORKSPACE_ROOT

    for part in requested_path.parts:
        current = current / part

        if current.is_symlink():
            return proposal_error(
                "Symbolic links are not allowed."
            )

    target = (WORKSPACE_ROOT / requested_path).resolve()

    try:
        target.relative_to(WORKSPACE_ROOT)
    except ValueError:
        return proposal_error(
            "File must remain inside the workspace."
        )

    if not target.parent.is_dir():
        return proposal_error(
            "Destination directory does not exist."
        )

    if target.exists() and not target.is_file():
        return proposal_error(
            "Target is not a regular file."
        )

    # An edit must never silently become file creation.
    if is_edit_request and not target.is_file():
        return proposal_error(
            f"Cannot edit {requested_path.as_posix()}: "
            "file does not exist."
        )

    # --------------------------------------------------
    # STAGE 3: READ THE ORIGINAL FILE
    # --------------------------------------------------

    original_content = None

    if target.exists():

        read_result = read_file.invoke({
            "file_path": requested_path.as_posix()
        })

        read_data = json.loads(read_result)

        if not isinstance(read_data, dict):
            return proposal_error(
                "Could not read the original file."
            )

        if not read_data.get("success"):
            return proposal_error(
                read_data.get(
                    "error",
                    "Could not read the original file.",
                )
            )

        original_content = read_data.get("content")

        if not isinstance(original_content, str):
            return proposal_error(
                "Original file content is unavailable."
            )

    # --------------------------------------------------
    # STAGE 4: PREPARE FILE CONTEXT
    # --------------------------------------------------

    if original_content is not None:

        file_context = f"""
This file already exists.

Target file:
{requested_path.as_posix()}

Original file contents:

<original_file>
{original_content}
</original_file>

Instructions:
- Use the original contents as the starting point.
- Preserve unrelated code exactly.
- Apply only the user's requested changes.
- Return the complete updated file.
"""

    else:

        file_context = """
This is a new file.

Generate its complete contents based on the user's request.
"""

    # --------------------------------------------------
    # STAGE 5: GENERATE THE PROPOSAL
    # --------------------------------------------------

    system_prompt = """
You are CodePilot AI's file change proposal generator.

Return ONLY the complete file contents.

Rules:
- Do not return JSON.
- Do not include explanations.
- Do not include Markdown code fences.
- Do not choose or change the filename.
- Treat the user's request as the only source of requested changes.
- Preserve unrelated original code exactly.
- Preserve existing functionality.
- Do not add unrequested features.
- Return the complete file, not just modified lines.
- Preserve correct Python syntax and indentation.
"""

    prompt = f"""
User's exact request:
{user_request}

Target filename:
{requested_path.as_posix()}

Original file information:
{file_context}

Prepare the complete file contents.

Important:
Only implement what the user explicitly requested.
Do not copy additional modifications from earlier suggestions.
"""

    try:
        response = ask_llm(
            system_prompt,
            prompt,
        )

        content = response.strip()

        # Remove an outer Markdown code fence if the LLM
        # accidentally includes one.
        fenced_match = re.fullmatch(
            r"```[^\n]*\n(.*?)\n```",
            content,
            flags=re.DOTALL,
        )

        if fenced_match:
            content = fenced_match.group(1)

        if not content:
            raise ValueError("Generated file content is empty.")

        return {
            "pending_write": {
                "file_path": requested_path.as_posix(),
                "content": content,
            }
        }

    except Exception as exc:
        return proposal_error(
            f"Could not prepare a safe file proposal: {exc}."
        )
