
import json

import app.tools.filesystem as filesystem


def test_list_files(monkeypatch, tmp_path):
    # Create a temporary workspace.
    monkeypatch.setattr(filesystem, "WORKSPACE_ROOT", tmp_path)

    (tmp_path / "main.py").write_text(
        "print('Hello')",
        encoding="utf-8",
    )

    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "config.py").write_text(
        "DEBUG = True",
        encoding="utf-8",
    )

    result = filesystem.list_files.invoke({
        "directory": ".",
        "recursive": True,
        "max_entries": 200,
    })

    data = json.loads(result)

    assert data["success"] is True
    assert data["total_entries"] == 3


def test_list_files_rejects_outside_workspace(monkeypatch, tmp_path):
    monkeypatch.setattr(filesystem, "WORKSPACE_ROOT", tmp_path)

    result = filesystem.list_files.invoke({
        "directory": "../",
    })

    data = json.loads(result)

    assert data["success"] is False
    assert "outside workspace" in data["error"].lower()


def test_list_files_rejects_absolute_path(monkeypatch, tmp_path):
    monkeypatch.setattr(filesystem, "WORKSPACE_ROOT", tmp_path)

    result = filesystem.list_files.invoke({
        "directory": "D:/Users",
    })

    data = json.loads(result)

    assert data["success"] is False
