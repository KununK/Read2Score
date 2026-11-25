"""Bounded access to one source snapshot in an isolated Docker worker."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path, PurePosixPath
import re
import select
import signal
import stat
import subprocess
import sys
from time import monotonic


WORKER_IMAGE = "python@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534"
MAX_RESULTS = 40
MAX_LINE_CHARS = 400
MAX_FILE_BYTES = 256 * 1024
MAX_SCAN_BYTES = 16 * 1024 * 1024
MAX_SCAN_FILES = 4_000
MAX_QUERY_CHARS = 256
MAX_CONTEXT_LINES = 10
MAX_CONFIGURED_READ_LINES = 400
MAX_REQUEST_BYTES = 16 * 1024
MAX_BODY_BYTES = 490 * 1024
MAX_RESPONSE_BYTES = 512 * 1024
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
DIRECTORY_FLAGS = FILE_FLAGS | os.O_DIRECTORY


class WorkerError(RuntimeError):
    """The read-only worker could not serve the task."""


def error(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}}


def relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or "\x00" in value or "\\" in value or {"..", ".git"}.intersection(path.parts):
        raise ValueError("Expected a relative path within the source snapshot.")
    return path


class Repository:
    def __init__(self, root: Path, max_read_lines: int) -> None:
        if not 1 <= max_read_lines <= MAX_CONFIGURED_READ_LINES:
            raise ValueError("Invalid maximum lines per read.")
        self.root = root
        self.max_read_lines = max_read_lines

    @contextmanager
    def open(self, path: PurePosixPath, *, directory: bool) -> Iterator[int]:
        descriptor = os.open(self.root, DIRECTORY_FLAGS)
        try:
            for index, part in enumerate(path.parts):
                is_directory = directory or index < len(path.parts) - 1
                flags = DIRECTORY_FLAGS if is_directory else FILE_FLAGS | os.O_NONBLOCK
                child = os.open(part, flags, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
            if not directory and not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise ValueError("Expected a regular source file.")
            yield descriptor
        finally:
            os.close(descriptor)

    def entries(self, path: PurePosixPath) -> list[tuple[str, str]]:
        entries = []
        with self.open(path, directory=True) as descriptor, os.scandir(descriptor) as scan:
            for entry in scan:
                if entry.name == ".git" or "\\" in entry.name:
                    continue
                if entry.is_dir(follow_symlinks=False):
                    entries.append((entry.name, "directory"))
                elif entry.is_file(follow_symlinks=False):
                    entries.append((entry.name, "file"))
        return sorted(entries)

    def files(self, path: PurePosixPath) -> Iterator[PurePosixPath]:
        directories = [path]
        while directories:
            directory = directories.pop()
            children = []
            for name, kind in self.entries(directory):
                if kind == "file":
                    yield directory / name
                else:
                    children.append(directory / name)
            directories.extend(reversed(children))

    def text(self, path: PurePosixPath) -> tuple[str | None, int, bool]:
        with self.open(path, directory=False) as descriptor:
            with os.fdopen(descriptor, "rb", closefd=False) as file:
                data = file.read(MAX_FILE_BYTES + 1)
        prefix = data[:MAX_FILE_BYTES]
        content = None if b"\x00" in prefix else prefix.decode("utf-8", errors="replace")
        return content, len(data), len(data) > MAX_FILE_BYTES

    def list_directory(self, path: str = ".") -> dict:
        directory = relative_path(path)
        entries = self.entries(directory)
        return {
            "path": directory.as_posix(),
            "entries": [{"name": name, "type": kind} for name, kind in entries[:MAX_RESULTS]],
            "truncated": len(entries) > MAX_RESULTS,
        }

    def find_files(self, pattern: str, path: str = ".") -> dict:
        if not 1 <= len(pattern) <= MAX_QUERY_CHARS:
            raise ValueError("Invalid filename pattern length.")
        matches = []
        for index, file in enumerate(self.files(relative_path(path)), start=1):
            if index > MAX_SCAN_FILES:
                return {"files": matches, "truncated": True}
            if fnmatchcase(file.name, pattern):
                if len(matches) == MAX_RESULTS:
                    return {"files": matches, "truncated": True}
                matches.append(file.as_posix())
        return {"files": matches, "truncated": False}

    def read_file(self, path: str, start_line: int = 1, line_count: int = 100) -> dict:
        if start_line < 1 or not 1 <= line_count <= self.max_read_lines:
            raise ValueError("Invalid line range.")
        file = relative_path(path)
        content, _, truncated = self.text(file)
        if content is None:
            raise ValueError("Expected a text file.")
        lines = content.splitlines()
        stop = start_line - 1 + line_count
        window = lines[start_line - 1:stop]
        result = []
        size = 0
        for line in window:
            clipped = line[:MAX_LINE_CHARS]
            size += len(json.dumps(clipped)) + 2
            if size > MAX_BODY_BYTES:
                break
            result.append(clipped)
        return {
            "path": file.as_posix(), "start_line": start_line, "lines": result,
            "truncated": truncated or stop < len(lines) or len(result) < len(window)
            or any(len(line) > MAX_LINE_CHARS for line in window),
        }

    def search_code(
        self, query: str, path: str = ".", *,
        file_glob: str | None = None, regex: bool = False, context_lines: int = 0,
    ) -> dict:
        if not 1 <= len(query) <= MAX_QUERY_CHARS or "\n" in query:
            raise ValueError("Expected a bounded, single-line query.")
        if file_glob is not None and not 1 <= len(file_glob) <= MAX_QUERY_CHARS:
            raise ValueError("Invalid filename pattern length.")
        if not 0 <= context_lines <= MAX_CONTEXT_LINES:
            raise ValueError("Expected zero to ten surrounding lines.")
        scope = relative_path(path)
        try:
            with self.open(scope, directory=True):
                pass
        except NotADirectoryError:
            candidates = iter((scope,))
        else:
            candidates = self.files(scope)
        if not regex:
            return self.scan(candidates, lambda line: line.find(query), file_glob, context_lines)
        try:
            pattern = re.compile(query)
        except (re.error, OverflowError, RecursionError) as exc:
            raise ValueError("Invalid regular expression.") from exc

        def offset(line: str) -> int:
            match = pattern.search(line)
            return -1 if match is None else match.start()

        def expired(_signum, _frame):
            raise ValueError("Regular expression search timed out.")

        previous = signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, 3)
        try:
            return self.scan(candidates, offset, file_glob, context_lines)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    def scan(self, candidates, offset, file_glob, context_lines) -> dict:
        matches = []
        scanned = response_size = 0
        truncated = False
        for index, file in enumerate(candidates, start=1):
            if index > MAX_SCAN_FILES or scanned >= MAX_SCAN_BYTES:
                return {"matches": matches, "truncated": True}
            if file_glob is not None and not fnmatchcase(file.name, file_glob):
                continue
            content, size, clipped = self.text(file)
            scanned += size
            truncated |= clipped
            if content is None:
                continue
            lines = content.splitlines()
            for number, line in enumerate(lines):
                position = offset(line)
                if position < 0:
                    continue
                if len(matches) == MAX_RESULTS:
                    return {"matches": matches, "truncated": True}
                start = max(0, position - 80)
                match = {"path": file.as_posix(), "line": number + 1, "text": line[start:start + MAX_LINE_CHARS]}
                truncated |= start > 0 or len(line) > MAX_LINE_CHARS
                if context_lines:
                    neighbors = {
                        "context_before": range(max(0, number - context_lines), number),
                        "context_after": range(number + 1, min(len(lines), number + 1 + context_lines)),
                    }
                    for key, indices in neighbors.items():
                        match[key] = [{"line": i + 1, "text": lines[i][:MAX_LINE_CHARS]} for i in indices]
                        truncated |= any(len(lines[i]) > MAX_LINE_CHARS for i in indices)
                response_size += len(json.dumps(match)) + 2
                if response_size > MAX_BODY_BYTES:
                    return {"matches": matches, "truncated": True}
                matches.append(match)
        return {"matches": matches, "truncated": truncated}


ARGUMENT_TYPES = {
    "path": str, "pattern": str, "query": str, "start_line": int, "line_count": int,
    "file_glob": str, "regex": bool, "context_lines": int,
}
TOOL_NAMES = ("list_directory", "find_files", "search_code", "read_file")


def handle(repository: Repository, request: object) -> dict:
    if not isinstance(request, dict) or set(request) != {"tool", "arguments"}:
        return error("invalid_request", "Expected a tool name and arguments.")
    name = request["tool"]
    if name not in TOOL_NAMES:
        return error("unsupported_tool", "The requested tool is unavailable.")
    arguments = request["arguments"]
    if not isinstance(arguments, dict) or any(type(value) is not ARGUMENT_TYPES.get(key) for key, value in arguments.items()):
        return error("invalid_arguments", "Expected named arguments of the documented types.")
    try:
        return {"ok": True, "result": getattr(repository, name)(**arguments)}
    except TypeError:
        return error("invalid_arguments", "Arguments do not match the selected tool.")
    except ValueError as exc:
        return error("invalid_arguments", str(exc))
    except OSError:
        return error("path_unavailable", "The requested snapshot path could not be opened.")


def serve(max_read_lines: int) -> None:
    repository = Repository(Path("/repository"), max_read_lines)
    while line := sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1):
        if len(line) > MAX_REQUEST_BYTES:
            break
        try:
            request = json.loads(line)
        except (ValueError, RecursionError):
            response = error("invalid_request", "Expected JSON on a single line.")
        else:
            response = handle(repository, request)
        print(json.dumps(response), flush=True)


def receive(descriptor: int, timeout: int) -> dict:
    deadline = monotonic() + timeout
    line = bytearray()
    while not line.endswith(b"\n"):
        remaining = deadline - monotonic()
        if remaining <= 0 or not select.select([descriptor], [], [], remaining)[0]:
            raise WorkerError("Timed out waiting for the read-only worker.")
        block = os.read(descriptor, 65536)
        if not block:
            raise WorkerError("The read-only worker closed its output.")
        line.extend(block)
        if len(line) > MAX_RESPONSE_BYTES:
            raise WorkerError("The read-only worker response exceeds the size limit.")
    try:
        response = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise WorkerError("The read-only worker returned invalid JSON.") from exc
    if not isinstance(response, dict) or type(response.get("ok")) is not bool:
        raise WorkerError("The read-only worker returned an invalid response.")
    return response


@contextmanager
def open_worker(snapshot: Path, max_read_lines: int, timeout: int, image: str = WORKER_IMAGE):
    snapshot = snapshot.resolve(strict=True)
    module = Path(__file__).resolve()
    if not snapshot.is_dir() or any("," in str(path) for path in (snapshot, module)):
        raise WorkerError("Expected a source snapshot directory without commas in its path.")
    if image != WORKER_IMAGE:
        raise WorkerError("The requested read-only image differs from the pinned image.")
    command = [
        "docker", "run", "--rm", "--interactive", "--pull=never", "--network=none",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user", "65534:65534",
        "--mount", f"type=bind,source={snapshot},target=/repository,readonly,bind-recursive=disabled",
        "--mount", f"type=bind,source={module},target=/opt/readonly.py,readonly",
        "--entrypoint", "/usr/local/bin/python3", image, "-E", "-S", "-B", "-u", "/opt/readonly.py", str(max_read_lines),
    ]
    environment = {key: value for key, value in os.environ.items() if key != "DEEPSEEK_API_KEY"}
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=environment) as process:
        writer, reader = process.stdin, process.stdout.fileno()

        def invoke(name, arguments):
            line = json.dumps({"tool": name, "arguments": arguments}).encode() + b"\n"
            if len(line) > MAX_REQUEST_BYTES:
                return error("request_too_large", "Request exceeds the size limit.")
            try:
                writer.write(line)
                writer.flush()
                return receive(reader, timeout)
            except OSError as exc:
                raise WorkerError("Could not communicate with the read-only worker.") from exc

        try:
            if not invoke("list_directory", {})["ok"]:
                raise WorkerError("The Docker worker could not read the source snapshot.")
            yield invoke
        finally:
            try:
                writer.close()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    serve(int(sys.argv[1]))
