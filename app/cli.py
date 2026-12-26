
import json
import uuid
from pathlib import Path
import difflib
from app.config import MODEL_NAME
from app.graph.workflow import build_graph
from app.tools.filesystem import WORKSPACE_ROOT, write_file



def approve_and_write(proposal):
    """Display a file diff and write only after explicit approval."""

    if not isinstance(proposal, dict):
        return

    file_path = proposal.get("file_path")
    content = proposal.get("content")

    if not isinstance(file_path, str) or not file_path.strip():
        print("Invalid file proposal. No file was written.\n")
        return

    if not isinstance(content, str):
        print("Invalid file content. No file was written.\n")
        return

    requested_path = Path(file_path)

    # Reject absolute paths and traversal.
    if requested_path.is_absolute() or ".." in requested_path.parts:
        print("Unsafe file path. No file was written.\n")
        return

    # Reject symbolic links in the destination path.
    current = WORKSPACE_ROOT

    for part in requested_path.parts:
        current = current / part

        if current.is_symlink():
            print("Symbolic links are not allowed. No file was written.\n")
            return

    target = (WORKSPACE_ROOT / requested_path).resolve()

    try:
        target.relative_to(WORKSPACE_ROOT)
    except ValueError:
        print("File must be inside the workspace. No file was written.\n")
        return

    if not target.parent.is_dir():
        print("Destination directory does not exist.\n")
        return

    if target.exists() and not target.is_file():
        print("Destination is not a regular file.\n")
        return

    overwrite = target.exists()

    # Read the existing content for comparison.
    original_content = ""

    if overwrite:
        try:
            original_content = target.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            print(f"Unable to read existing file: {exc}\n")
            return

    # Generate unified diff.
    diff = difflib.unified_diff(
        original_content.splitlines(keepends=True),
        content.splitlines(keepends=True),
        fromfile=f"a/{requested_path.as_posix()}",
        tofile=f"b/{requested_path.as_posix()}",
        lineterm="",
    )

    diff_text = "".join(diff)

    print("\n" + "=" * 52)
    print("             FILE CHANGE PROPOSAL")
    print("=" * 52)
    print(f"File: {requested_path.as_posix()}")

    if overwrite:
        print("\nProposed changes (Git-style diff):")
    else:
        print("\nNew file content:")

    print("-" * 52)

    if overwrite:
        if diff_text:
            print(diff_text)
        else:
            print("No changes detected.")
    else:
        print(content)

    print("-" * 52)

    if overwrite and original_content == content:
        print("\nNo changes detected. Nothing to write.\n")
        return

    # Require explicit approval.
    if overwrite:
        print("\nThis file already exists.")
        confirmation = input(
            "Do you explicitly approve these changes? (yes/no): "
        ).strip().lower()

        if confirmation != "yes":
            print("Changes rejected. No modifications made.\n")
            return
    else:
        confirmation = input(
            "\nDo you approve creating this file? (yes/no): "
        ).strip().lower()

        if confirmation != "yes":
            print("File creation rejected. No file was written.\n")
            return

    # Write only after approval.
    try:
        result = write_file.invoke({
            "file_path": requested_path.as_posix(),
            "content": content,
            "overwrite": overwrite,
        })

        result_data = json.loads(result)

        if result_data.get("success"):
            print("\nFile operation successful!")
            print(f"File: {result_data.get('file')}")
        else:
            print("\nFile operation failed.")
            print(result_data.get("error", "Unknown error."))

    except Exception as exc:
        print(f"\nUnable to write file: {exc}")

    print()


def main():
    print("=" * 52)
    print("                 CODEPILOT AI")
    print("=" * 52)
    print(f"Model: {MODEL_NAME}")
    print("Modes: code generation | debugging | review | explanation")
    print("Type 'exit' to quit. Type 'new' to start a fresh conversation.\n")

    agent = build_graph()
    thread_id = "codepilot-local-user"

    while True:
        try:
            user_input = input("You: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if user_input.lower() == "new":
            thread_id = f"codepilot-{uuid.uuid4()}"
            print("Started a fresh conversation.\n")
            continue

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        try:
            output = agent.invoke(
                {"user_request": user_input},
                config=config,
            )

            print(f"\n[Task: {output.get('task', 'unknown')}]")
            print(
                f"CodePilot:\n"
                f"{output.get('result', 'No response returned.')}\n"
            )

            # Handle any proposed file change.
            proposal = output.get("pending_write")

            if proposal:
                approve_and_write(proposal)

        except Exception as exc:
            print("\nCodePilot encountered an error.")
            print(f"Details: {exc}")
            print(
                "Check that Ollama is running and "
                "the configured model is installed.\n"
            )


if __name__ == "__main__":
    main()
