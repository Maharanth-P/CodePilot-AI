import json
import uuid
import traceback
from pathlib import Path

from app.llm import llm
from app.graph.workflow import build_graph
from app.graph.nodes import normalize_task
from app.tools import list_files, read_file, search_code
from app.tools.filesystem import write_file, WORKSPACE_ROOT


passed = 0
failed = 0


def check(name, function):
    global passed, failed

    print(f"\n[TEST] {name}")

    try:
        result = function()

        if result is False:
            raise AssertionError("Test returned False")

        print("[PASS]", name)
        passed += 1

    except Exception as error:
        print("[FAIL]", name)
        print("Reason:", error)
        failed += 1


def parse_result(result):
    if isinstance(result, str):
        return json.loads(result)
    return result


# --------------------------------------------------
# 1. IMPORT CHECK
# --------------------------------------------------

def test_imports():
    import app
    import app.cli
    import app.graph.nodes
    import app.graph.workflow
    import app.tools.filesystem

    return True


# --------------------------------------------------
# 2. OLLAMA CONNECTION
# --------------------------------------------------

def test_ollama():
    response = llm.invoke("Reply with exactly: CodePilot Ready")

    if not response.content:
        raise AssertionError("Ollama returned an empty response")

    print("Model response:", response.content)
    return True


# --------------------------------------------------
# 3. LANGGRAPH WORKFLOW
# --------------------------------------------------

def test_workflow():
    graph = build_graph()

    if graph is None:
        raise AssertionError("Graph was not created")

    return True


# --------------------------------------------------
# 4. TASK CLASSIFICATION
# --------------------------------------------------

def test_classification():
    cases = {
        "Fix the bug in my code": "debug",
        "Review my Python code": "review",
        "Explain Python functions": "explain",
        "Generate a Python program": "generate",
    }

    for request, expected in cases.items():
        actual = normalize_task("", request)

        print(f"{request} -> {actual}")

        if actual != expected:
            raise AssertionError(
                f"Expected {expected}, received {actual}"
            )

    return True


# --------------------------------------------------
# 5. LIST FILES
# --------------------------------------------------

def test_list_files():
    result = parse_result(
        list_files.invoke({"directory": "."})
    )

    if not result.get("success"):
        raise AssertionError(result)

    return True


# --------------------------------------------------
# 6. READ FILE
# --------------------------------------------------

def test_read_file():
    result = parse_result(
        read_file.invoke({"file_path": "main.py"})
    )

    if not result.get("success"):
        raise AssertionError(result)

    if not isinstance(result.get("content"), str):
        raise AssertionError("File content is missing")

    return True


# --------------------------------------------------
# 7. SEARCH CODE
# --------------------------------------------------

def test_search_code():
    result = parse_result(
        search_code.invoke({
            "query": "def ",
            "directory": ".",
            "recursive": True,
            "max_results": 100,
        })
    )

    if not result.get("success"):
        raise AssertionError(result)

    print("Files searched:", result.get("files_searched"))
    print("Matches found:", result.get("matches_found"))

    return True


# --------------------------------------------------
# 8. WRITE FILE
# --------------------------------------------------

test_filename = f"__codepilot_test_{uuid.uuid4().hex}.txt"
test_content = "CodePilot automated test successful."


def test_write_file():
    result = parse_result(
        write_file.invoke({
            "file_path": test_filename,
            "content": test_content,
        })
    )

    if not result.get("success"):
        raise AssertionError(result)

    return True


# --------------------------------------------------
# 9. READ WRITTEN FILE
# --------------------------------------------------

def test_written_file():
    result = parse_result(
        read_file.invoke({
            "file_path": test_filename
        })
    )

    if not result.get("success"):
        raise AssertionError(result)

    if result.get("content") != test_content:
        raise AssertionError("Written content does not match")

    return True


# --------------------------------------------------
# 10. OVERWRITE PROTECTION
# --------------------------------------------------

def test_overwrite_protection():
    result = parse_result(
        write_file.invoke({
            "file_path": test_filename,
            "content": "This should not overwrite the file.",
            "overwrite": False,
        })
    )

    if result.get("success"):
        raise AssertionError("Overwrite protection failed")

    return True


# --------------------------------------------------
# 11. PATH SECURITY
# --------------------------------------------------

def test_path_security():
    result = parse_result(
        read_file.invoke({
            "file_path": "../main.py"
        })
    )

    if result.get("success"):
        raise AssertionError("Path traversal was accepted")

    return True


# --------------------------------------------------
# 12. CLEANUP
# --------------------------------------------------

def cleanup():
    target = WORKSPACE_ROOT / test_filename

    if target.exists() and target.is_file():
        target.unlink()

    return True


# --------------------------------------------------
# RUN ALL TESTS
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 55)
    print("             CODEPILOT AI TEST SUITE")
    print("=" * 55)

    tests = [
        ("Module imports", test_imports),
        ("Ollama connection", test_ollama),
        ("LangGraph compilation", test_workflow),
        ("Task classification", test_classification),
        ("List files tool", test_list_files),
        ("Read file tool", test_read_file),
        ("Search code tool", test_search_code),
        ("Write file tool", test_write_file),
        ("Read written file", test_written_file),
        ("Overwrite protection", test_overwrite_protection),
        ("Workspace path security", test_path_security),
    ]

    try:
        for name, function in tests:
            check(name, function)

    finally:
        check("Temporary file cleanup", cleanup)

    print("\n" + "=" * 55)
    print("              TEST SUMMARY")
    print("=" * 55)

    print("Passed:", passed)
    print("Failed:", failed)
    print("Total:", passed + failed)

    if failed == 0:
        print("\nALL TESTS PASSED!")
    else:
        print("\nSOME TESTS FAILED. Check the errors above.")

    print("=" * 55)
