"""Read-only OpenHands tool over tracked files in the task checkout."""

import os
import subprocess
from pathlib import Path
from typing import Literal

from openhands.sdk.tool import Action, Tool, ToolAnnotations, ToolDefinition, ToolExecutor, register_tool
from openhands.tools.file_editor.definition import FileEditorAction, FileEditorObservation
from openhands.tools.file_editor.impl import FileEditorExecutor
from openhands.tools.terminal.constants import MAX_CMD_OUTPUT_SIZE
from pydantic import Field


class RepositoryAction(Action):
    command: Literal["list", "search", "view", "bytes"]
    path: str = Field(default=".", description="Repository file or directory; '.' is the root.")
    query: str = Field(default="", description="Literal text for case-insensitive search.")
    view_range: list[int] | None = Field(
        default=None, description="First and last line for view (1-based, -1 for EOF)."
    )
    offset: int = Field(
        default=0, ge=0, description="Character offset for list/search, byte offset for bytes."
    )


def observation(text, error=False):
    return FileEditorObservation.from_text(command="view", text=text, is_error=error)


def git_page(args, offset):
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace") as git:
        try:
            remaining = offset
            while remaining:
                chunk = git.stdout.read(min(remaining, MAX_CMD_OUTPUT_SIZE))
                if not chunk:
                    break
                remaining -= len(chunk)
            page = git.stdout.read(MAX_CMD_OUTPUT_SIZE + 1)
            if len(page) > MAX_CMD_OUTPUT_SIZE:
                hint = f"\n[Continue at offset {offset + MAX_CMD_OUTPUT_SIZE}]"
                return observation(page[:MAX_CMD_OUTPUT_SIZE] + hint)
            if git.wait() not in (0, 1):
                return observation("Git could not read the requested files.", error=True)
            return observation(page or "(no results)")
        finally:
            if git.poll() is None:
                git.kill()


class RepositoryReader(ToolExecutor):
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.git = ["git", "-C", str(self.root), "-c", "submodule.active=.", "--literal-pathspecs"]
        entries = subprocess.check_output([*self.git, "ls-files", "--recurse-submodules", "-z"])
        self.files = {os.fsdecode(entry) for entry in entries.split(b"\0") if entry}
        self.editor = FileEditorExecutor(workspace_root=str(self.root))

    def __call__(self, action, conversation=None):
        try:
            relative = (self.root / action.path).relative_to(self.root)
            if ".." in relative.parts or ".git" in relative.parts:
                raise ValueError
            if action.command == "list":
                args = [*self.git, "ls-files", "--recurse-submodules", "--", str(relative)]
                return git_page(args, action.offset)
            if action.command == "search":
                if not action.query:
                    return observation("Supply the text to search for.", error=True)
                return git_page([
                    *self.git, "grep", "--recurse-submodules", "--no-textconv", "-n", "-I", "-i", "-F",
                    "-e", action.query, "--", str(relative),
                ], action.offset)

            file = (self.root / relative).resolve()
            if (str(relative) not in self.files or str(file.relative_to(self.root)) not in self.files
                    or not file.is_file()):
                raise ValueError
            if action.command == "bytes":
                with file.open("rb") as stream:
                    stream.seek(action.offset)
                    data = stream.read(MAX_CMD_OUTPUT_SIZE // 2)
                    more = stream.read(1)
                suffix = f"\n[Continue at byte offset {action.offset + len(data)}]" if more else ""
                return observation(data.hex() + suffix)
            return self.editor(FileEditorAction(command="view", path=str(file), view_range=action.view_range))
        except (OSError, ValueError, RuntimeError, OverflowError):
            return observation("Use a tracked file or directory inside the task checkout.", error=True)


class RepositoryTool(ToolDefinition[RepositoryAction, FileEditorObservation]):
    @classmethod
    def create(cls, conv_state):
        return [cls(
            action_type=RepositoryAction,
            observation_type=FileEditorObservation,
            description=(
                "Inspect task files. List tracked paths, search text, view files with the OpenHands "
                "viewer, or read raw bytes as hex."
            ),
            annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
            executor=RepositoryReader(conv_state.workspace.working_dir),
        )]


def readonly_tools():
    register_tool(RepositoryTool.name, RepositoryTool)
    return [Tool(name=RepositoryTool.name)]
