import json
import os
from pathlib import Path

from langchain_core.tools import tool


# CodePilot is only allowed to inspect this workspace.
WORKSPACE_ROOT = (
    Path(__file__).resolve().parents[2] / "workspace"
).resolve()


@tool
def list_files(
    directory: str = ".",
    recursive: bool = False,
    max_entries: int = 200,
) -> str:
    """
    List files and directories inside the CodePilot workspace.

    Args:
        directory: Workspace-relative directory to inspect.
        recursive: Whether to include nested directories.
        max_entries: Maximum number of entries to return.
    """
    try:
        # Validate entry limit.
        max_entries = max(1, min(max_entries, 1000))

        # Do not allow absolute paths.
        requested_path = Path(directory)

        if requested_path.is_absolute():
            return json.dumps({
                "success": False,
                "error": "Absolute paths are not allowed."
            })

        # Resolve and validate the requested directory.
        target = (WORKSPACE_ROOT / requested_path).resolve()

        try:
            target.relative_to(WORKSPACE_ROOT)
        except ValueError:
            return json.dumps({
                "success": False,
                "error": "Access outside workspace is not allowed."
            })

        if not target.exists():
            return json.dumps({
                "success": False,
                "error": "Directory does not exist."
            })

        if not target.is_dir():
            return json.dumps({
                "success": False,
                "error": "Requested path is not a directory."
            })

        entries = []
        pending = [target]

        ignored = {
            ".git",
            ".venv",
            "venv",
            "__pycache__",
            ".pytest_cache",
            "node_modules",
        }

        while pending and len(entries) < max_entries:
            current = pending.pop(0)

            for item in sorted(current.iterdir(), key=lambda p: p.name.lower()):

                # Skip symbolic links for safety.
                if item.is_symlink():
                    continue

                if item.name in ignored:
                    continue

                relative = item.relative_to(WORKSPACE_ROOT)

                entries.append({
                    "name": item.name,
                    "path": relative.as_posix(),
                    "type": "directory" if item.is_dir() else "file",
                })

                if (
                    recursive
                    and item.is_dir()
                    and len(entries) < max_entries
                ):
                    pending.append(item)

                if len(entries) >= max_entries:
                    break

        return json.dumps({
            "success": True,
            "workspace": str(WORKSPACE_ROOT),
            "directory": directory,
            "recursive": recursive,
            "total_entries": len(entries),
            "entries": entries,
        }, indent=2)

    except PermissionError:
        return json.dumps({
            "success": False,
            "error": "Permission denied while listing directory."
        })

    except OSError as exc:
        return json.dumps({
            "success": False,
            "error": f"Filesystem error: {exc}"
        })
@tool
def read_file(
    file_path: str,
    max_chars: int = 20000,
) -> str:
    """
    Read a text file inside the CodePilot workspace.

    Args:
        file_path: Relative path to the file inside workspace.
        max_chars: Maximum number of characters to return.
    """

    try:
        requested_path = Path(file_path)

        # Reject absolute paths.
        if requested_path.is_absolute():
            return json.dumps({
                "success": False,
                "error": "Absolute paths are not allowed."
            })

        # Resolve the requested path.
        target = (WORKSPACE_ROOT / requested_path).resolve()

        # Prevent access outside the workspace.
        try:
            target.relative_to(WORKSPACE_ROOT)
        except ValueError:
            return json.dumps({
                "success": False,
                "error": "Access outside workspace is not allowed."
            })

        # Check whether the file exists.
        if not target.exists():
            return json.dumps({
                "success": False,
                "error": "File does not exist."
            })

        # Only regular files can be read.
        if not target.is_file():
            return json.dumps({
                "success": False,
                "error": "Requested path is not a file."
            })

        # Restrict the amount of content returned.
        max_chars = max(1, min(max_chars, 100000))

        # Read at most max_chars + 1 characters.
        with target.open(
            "r",
            encoding="utf-8"
        ) as file:
            content = file.read(max_chars + 1)

        truncated = len(content) > max_chars

        if truncated:
            content = content[:max_chars]

        return json.dumps({
            "success": True,
            "file": target.relative_to(WORKSPACE_ROOT).as_posix(),
            "content": content,
            "characters_returned": len(content),
            "truncated": truncated,
        }, indent=2)

    except UnicodeDecodeError:
        return json.dumps({
            "success": False,
            "error": "File is not a valid UTF-8 text file."
        })

    except PermissionError:
        return json.dumps({
            "success": False,
            "error": "Permission denied while reading file."
        })

    except OSError:
        return json.dumps({
            "success": False,
            "error": "Filesystem error while reading file."
        })

@tool
def search_code(
    query: str,
    directory: str = ".",
    recursive: bool = True,
    case_sensitive: bool = False,
    max_results: int = 50,
) -> str:
    """
    Search for text inside files in the CodePilot workspace.

    Args:
        query: Text to search for.
        directory: Relative directory inside the workspace.
        recursive: Whether to search subdirectories.
        case_sensitive: Whether matching should be case-sensitive.
        max_results: Maximum number of matching lines to return.
    """
    try:
        if not query:
            return json.dumps({
                "success": False,
                "error": "Search query cannot be empty."
            })

        requested_path = Path(directory)

        if requested_path.is_absolute():
            return json.dumps({
                "success": False,
                "error": "Absolute paths are not allowed."
            })

        target = (WORKSPACE_ROOT / requested_path).resolve()

        try:
            target.relative_to(WORKSPACE_ROOT)
        except ValueError:
            return json.dumps({
                "success": False,
                "error": "Access outside workspace is not allowed."
            })

        if not target.exists():
            return json.dumps({
                "success": False,
                "error": "Directory does not exist."
            })

        if not target.is_dir():
            return json.dumps({
                "success": False,
                "error": "Requested path is not a directory."
            })

        max_results = max(1, min(max_results, 500))

        ignored_dirs = {
            ".git",
            ".venv",
            "venv",
            "__pycache__",
            ".pytest_cache",
            "node_modules",
        }

        search_query = query if case_sensitive else query.lower()

        matches = []
        files_searched = 0
        truncated = False
        max_file_size = 1_000_000  # 1 MB

        for root, dirs, files in os.walk(
            target,
            topdown=True,
            followlinks=False,
        ):
            # Skip ignored directories and symlink directories.
            dirs[:] = [
                name
                for name in dirs
                if name not in ignored_dirs
                and not (Path(root) / name).is_symlink()
            ]
            if not recursive:
                dirs.clear()

            for filename in files:
                file_path = Path(root) / filename

                # Skip symlinks and oversized files.
                if file_path.is_symlink():
                    continue

                try:
                    if file_path.stat().st_size > max_file_size:
                        continue

                    content = file_path.read_text(encoding="utf-8")
                    files_searched += 1

                except (UnicodeDecodeError, PermissionError, OSError):
                    continue

                relative_path = file_path.relative_to(
                    WORKSPACE_ROOT
                ).as_posix()

                for line_number, line in enumerate(
                    content.splitlines(),
                    start=1,
                ):
                    searchable_line = (
                        line if case_sensitive else line.lower()
                    )

                    if search_query in searchable_line:
                        if len(matches) >= max_results:
                            truncated = True
                            break

                        matches.append({
                            "file": relative_path,
                            "line": line_number,
                            "content": line.strip(),
                        })

                if truncated:
                    break

            if truncated:
                break

        return json.dumps({
            "success": True,
            "query": query,
            "files_searched": files_searched,
            "matches_found": len(matches),
            "truncated": truncated,
            "matches": matches,
        }, indent=2)

    except OSError:
        return json.dumps({
            "success": False,
            "error": "Filesystem error while searching."
        })
@tool
def write_file(
    file_path: str,
    content: str,
    overwrite: bool = False,
) -> str:
    """
    Write text content to a file inside the CodePilot workspace.

    Args:
        file_path: Relative destination path inside workspace.
        content: Text content to write.
        overwrite: Whether an existing file may be overwritten.
                   Must only be True after explicit user approval.
    """

    try:
        if not file_path or not file_path.strip():
            return json.dumps({
                "success": False,
                "error": "File path cannot be empty."
            })

        if not isinstance(content, str):
            return json.dumps({
                "success": False,
                "error": "File content must be text."
            })

        if len(content.encode("utf-8")) > 1_000_000:
            return json.dumps({
                "success": False,
                "error": "File content exceeds the 1 MB limit."
            })

        requested_path = Path(file_path)

        # Reject absolute paths.
        if requested_path.is_absolute():
            return json.dumps({
                "success": False,
                "error": "Absolute paths are not allowed."
            })

        # Reject traversal attempts.
        if ".." in requested_path.parts:
            return json.dumps({
                "success": False,
                "error": "Path traversal is not allowed."
            })

        target = WORKSPACE_ROOT / requested_path

        # Reject symlinks in the destination path.
        current = WORKSPACE_ROOT

        for part in requested_path.parts:
            current = current / part

            if current.is_symlink():
                return json.dumps({
                    "success": False,
                    "error": "Symbolic links are not allowed."
                })

        # Resolve and validate the destination.
        target = target.resolve()

        try:
            target.relative_to(WORKSPACE_ROOT)
        except ValueError:
            return json.dumps({
                "success": False,
                "error": "Writing outside the workspace is not allowed."
            })

        # Parent directory must already exist.
        if not target.parent.is_dir():
            return json.dumps({
                "success": False,
                "error": "Parent directory does not exist."
            })

        if target.exists() and not overwrite:
            return json.dumps({
                "success": False,
                "error": "File already exists. Explicit approval is required to overwrite it."
            })

        if target.exists() and not target.is_file():
            return json.dumps({
                "success": False,
                "error": "Destination is not a regular file."
            })

        # Write only after the caller has authorized the operation.
        mode = "w" if overwrite else "x"

        with target.open(
            mode,
            encoding="utf-8",
            newline="",
        ) as file:
            file.write(content)

        return json.dumps({
            "success": True,
            "file": target.relative_to(WORKSPACE_ROOT).as_posix(),
            "message": "File written successfully.",
            "characters_written": len(content),
            "overwritten": overwrite,
        }, indent=2)

    except FileExistsError:
        return json.dumps({
            "success": False,
            "error": "File already exists. No changes were made."
        })

    except PermissionError:
        return json.dumps({
            "success": False,
            "error": "Permission denied while writing file."
        })

    except OSError:
        return json.dumps({
            "success": False,
            "error": "Filesystem error while writing file."
        })
