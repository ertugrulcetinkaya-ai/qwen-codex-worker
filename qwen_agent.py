#!/usr/bin/env python3
"""Sandbox filesystem agent for the local Qwen worker."""

from __future__ import annotations

import asyncio
import contextvars
import copy
import errno
import fcntl
import hashlib
import json
import os
import re
import secrets
import selectors
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, cast
from urllib.parse import unquote, urlsplit

import anyio
import httpx

from qwen_input_limits import (
    MAX_ALLOW_SCOPES,
    MAX_ALLOWED_COMMANDS,
    MAX_COMMAND_BYTES,
    MAX_COMMAND_CHARS,
    MAX_MODEL_IDENTIFIER_BYTES,
    MAX_MODEL_IDENTIFIER_CHARS,
    MAX_PATH_BYTES,
    MAX_PATH_CHARS,
    MAX_READ_ONLY_SCOPES,
    MAX_TASK_BYTES,
    MAX_TASK_CHARS,
    MAX_VALIDATION_COMMANDS,
    MAX_VALIDATION_FAILURE_BYTES,
    MAX_VALIDATION_FAILURE_CHARS,
    MAX_VALIDATION_OUTPUT_PATHS,
    MAX_VALIDATION_READ_PATHS,
    InputLimitError,
    ensure_model_input,
    ensure_request_budget,
    read_bounded_file,
    validate_string_list,
    validate_text,
)
from qwen_omlx_auth import api_headers as _omlx_api_headers
from qwen_path_policy import forbidden_path_component_regex
from qwen_path_policy import is_forbidden_path as _is_forbidden_path
from qwen_task_budget import (
    MAX_VALIDATION_REPAIR_ROUNDS,
    RepairBudgetBlocked,
    RepairBudgetCompleted,
    RepairBudgetError,
    RepairBudgetExhausted,
    RepairBudgetIdentityError,
    RepairBudgetStorageError,
    RepairBudgetStore,
    validate_task_id,
)
from qwen_worker_server import (
    DEFAULT_MODEL,
    HTTP_TIMEOUT,
    MAX_AGENT_FINAL_CONTENT_BYTES,
    MAX_AGENT_FINAL_CONTENT_CHARS,
    MAX_GENERATION_SECONDS,
    MAX_OUTPUT_TOKENS,
    MAX_REASONING_CONTENT_BYTES,
    MAX_REASONING_CONTENT_CHARS,
    MAX_SSE_EVENT_BYTES,
    MAX_STREAM_BYTES,
    MAX_STREAM_EVENTS,
    PRESENCE_PENALTY,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    BoundedSSEParser,
    StreamLimitError,
    StreamLimits,
    _bounded_stream_text,
    _configured_base_url,
    _elapsed_ms,
    _generation_memory_hint,
    _metadata,
    _preflight,
    _read_bounded_response_excerpt,
    _retry_telemetry,
    _start_generation_request,
    _transport_error_kind,
)

MAX_AGENT_ACTIONS = 30
MAX_PROTOCOL_ERRORS = 3
MAX_IDENTICAL_ACTION_REPEATS = 4
MAX_READ_BYTES = 64_000
MAX_READ_CHARS = 40_000
MAX_RANGE_READ_SCAN_BYTES = 16_000_000
MAX_GREP_FILES = 500
MAX_GREP_MATCHES = 100
MAX_GREP_RESPONSE_CHARS = 20_000
MAX_GREP_RESPONSE_BYTES = 80_000
MAX_GREP_FILE_BYTES = 4_000_000
MAX_GREP_TOTAL_BYTES = 16_000_000
MAX_WRITE_BYTES = 1_000_000
MAX_ACTION_TEXT_CHARS = MAX_AGENT_FINAL_CONTENT_CHARS
MAX_ACTION_TEXT_BYTES = MAX_AGENT_FINAL_CONTENT_BYTES
MAX_COMMAND_OUTPUT_CHARS = 8_000
COMMAND_TIMEOUT_SECONDS = 120
DEFAULT_JOB_TIMEOUT_SECONDS = 900
MAX_JOB_TIMEOUT_SECONDS = 3600


@dataclass
class JobControl:
    task_id: str
    sandbox: str
    cancel: threading.Event
    last_stage: str = "PRECHECK"
    status: str = "running"
    resumable: bool = False
    model_calls: int = 0
    actions: int = 0
    agent: SandboxAgent | None = None
    deadline: asyncio.Timeout | None = None

    def mark_cancelled(self) -> None:
        self.status = "timed_out" if self.deadline is not None and self.deadline.expired() else "cancelled"
        self.cancel.set()

    def reported_status(self) -> str:
        if self.cancel.is_set() and self.status != "timed_out":
            return "cancelled"
        return self.status


_job_control: contextvars.ContextVar[JobControl | None] = contextvars.ContextVar(
    "qwen_job_control", default=None
)
_job_statuses: dict[str, JobControl] = {}
_job_statuses_lock = threading.Lock()


def get_job_status(sandbox: str | Path) -> dict[str, Any] | None:
    key = str(Path(sandbox).expanduser().resolve(strict=True))
    with _job_statuses_lock:
        job = _job_statuses.get(key)
        if job is None:
            return None
        return {"task_id": job.task_id, "status": job.reported_status(),
                "last_stage": job.last_stage, "resumable": job.resumable}


class _CommandCancelled(Exception):
    pass


async def _run_blocking(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Wait for worker cleanup before propagating cancellation or releasing the lock."""
    job = _job_control.get()
    worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        if job is not None:
            job.mark_cancelled()
        with anyio.CancelScope(shield=True):
            try:
                await asyncio.shield(worker)
            except AgentError as exc:
                if job is not None and str(exc) != "command cancelled":
                    job.resumable = False
            except Exception:
                if job is not None:
                    job.resumable = False
        raise
MAX_COMMAND_TRACKED_FILES = 1_024
MAX_COMMAND_TRACKED_BYTES = 8_000_000
# These limits count Python characters in the model messages, including the
# system prompt, stable base context, compact state, and recent interactions.
MAX_AGENT_HISTORY_CHARS = 200_000
AGENT_OUTPUT_RESERVE_CHARS = MAX_OUTPUT_TOKENS * 4
MAX_AGENT_BASE_CONTEXT_CHARS = 144_000
MAX_AGENT_STATE_SUMMARY_CHARS = 8_000
MAX_AGENT_RECENT_CHARS = 44_000
MAX_AGENT_RECENT_INTERACTIONS = 6
ACTION_REPEAT_WINDOW = MAX_AGENT_RECENT_INTERACTIONS
MAX_AGENT_PINNED_READ_FILES = 6
MAX_AGENT_PINNED_READ_CHARS = 64_000
MIN_PINNED_READ_CHARS = 2_048
MAX_DISCOVERY_ACTIONS_WITHOUT_PROGRESS = 22
DISCOVERY_PROGRESS_WARNING_AT = 12
DISCOVERY_ACTIONS_BEFORE_REQUIRED_EDIT = 6
DISCOVERY_ACTIONS_AFTER_FAILED_VALIDATION = 3
MAX_AGENT_STATE_EVENTS = 100
MAX_AGENT_VALIDATION_FAILURE_CHARS = 8_000
MAX_AGENT_CONTEXT_LIST_CHARS = 4_000
MAX_PINNED_FAILURE_CHARS = 4_000
# Allow one initial host check followed by at most three code repair rounds.
MAX_VALIDATION_ROUNDS = MAX_VALIDATION_REPAIR_ROUNDS + 1
AGENT_SYSTEM_PROMPT = """You are a constrained code implementation worker operating only inside the
explicit sandbox supplied by the caller.

Use exactly one JSON action per turn. Never emit a unified diff, markdown
fences, shell script, or implementation essay. The worker executes only
validated actions.

Available actions:
{"action":"read","path":"relative/path","start_line":1,"end_line":80}
{"action":"grep","query":"text","paths":["relative/path-or-directory"]}
{"action":"replace","path":"relative/file","old":"exact text","new":"replacement text"}
{"action":"replace","path":"relative/file","old":"exact text","new":"replacement text","count":2}
{"action":"write","path":"relative/new-file","content":"full file content"}
{"action":"run","command":"one explicitly allowed command"}
{"action":"done","summary":"short completion summary"}

Read and write only paths allowed by the caller. Do not access secrets,
credentials, .env files, or paths outside the sandbox. Use replace for small
edits. Write is primarily for creating a new file; an existing non-empty file
may be rewritten only after that exact file has had a complete explicit read
and has not changed since that read. A grep never counts as a complete read.
If a full read reports that a file exceeds its limit, use a targeted grep or a
bounded read with start_line and end_line; do not repeat the unbounded read.
A replace.old string must be copied exactly from previously read file content.
Successful replace and write actions invalidate prior full-read proof, so read
the file again before a later full overwrite. After an action-validation error,
use the returned validation error to correct the next action; do not repeat the
same invalid action unchanged. The done action must always include a non-empty
summary. Stop with done when the filesystem state satisfies the task. Done
only means that you have finished editing; the host may run required validation
commands afterward, and a model-run command is not proof that the task is
validated.

Reuse a complete file read already present in the recent conversation when the
file has not changed. Do not spend another model turn rereading it unless the
previous read was partial, has fallen out of context, or a successful edit or
command may have changed the file.

Before the first action, make a short internal plan of 2-5 concrete steps.
Find the relevant implementation, tests, and direct dependencies with targeted
grep/read actions; avoid broad directory scans and repeated complete reads.
Before editing, verify every referenced class, constructor, enum, method, and
field against its declaration in the current source. Read direct dependencies
that define those APIs, and check every affected test and caller before making
multi-file changes. Never invent a symbol from a test name or task description.
If an initial external validation failure is provided, start from its failing
assertion or traceback and inspect only the implicated implementation and direct
dependencies. Do not spend an action rerunning the same known failing check before
making a relevant edit.
After the smallest coherent edit, run the most relevant allowlisted test and
use its exact output to repair failures before done. The host may run intermediate
checks after each mutation; treat failures as repair feedback and complete any
related changes in other files. The host runs required final checks after done.
Return to the implementation file named by
the diagnostic, verify the referenced API, and make a targeted correction before
running that same check again. For multi-file edits, keep callers, declarations,
tests, and dependencies consistent. Reserve actions for a test, any needed
repair, and done. Do not repeat an identical action when the same result is
already in the retained conversation; choose new evidence or make progress
instead. If required host validation fails, inspect that failure and repair the
in-scope code or successfully rerun the failing required command before emitting
done again.
After a required test or compiler failure, use at most three targeted reads or
greps before making a relevant repair or successfully rerunning the failed
command. Repeated inspection without a source change is not progress.
"""

AGENT_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "qwen_worker_action",
        "strict": False,
        "schema": {
            "oneOf": [
                {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["read"]},
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["action", "path"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["grep"]},
                        "query": {"type": "string"},
                        "paths": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["action", "query"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["replace"]},
                        "path": {"type": "string"},
                        "old": {"type": "string"},
                        "new": {"type": "string"},
                        "count": {"type": "integer"},
                    },
                    "required": ["action", "path", "old", "new"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["write"]},
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["action", "path", "content"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["run"]},
                        "command": {"type": "string"},
                    },
                    "required": ["action", "command"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["done"]},
                        "summary": {"type": "string"},
                    },
                    "required": ["action", "summary"],
                    "additionalProperties": False,
                },
            ],
        },
    },
}
EDIT_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "qwen_worker_edit",
        "strict": False,
        "schema": {
            "oneOf": [
                alternative
                for alternative in AGENT_RESPONSE_FORMAT["json_schema"]["schema"]["oneOf"]
                if alternative["properties"]["action"]["enum"]
                in (["replace"], ["write"])
            ]
        },
    },
}


def _edit_response_format_for_paths(
    editable_file_paths: Iterable[str] | None,
    *,
    repair_read_path: str | None = None,
) -> dict[str, Any]:
    """Constrain repair actions to writable files and an optional refresh read."""
    if repair_read_path is None:
        response_format = copy.deepcopy(EDIT_RESPONSE_FORMAT)
    else:
        response_format = copy.deepcopy(AGENT_RESPONSE_FORMAT)
        response_format["json_schema"]["name"] = "qwen_worker_repair_read"
        response_format["json_schema"]["schema"]["oneOf"] = [
            alternative
            for alternative in response_format["json_schema"]["schema"]["oneOf"]
            if alternative["properties"]["action"]["enum"][0] == "read"
        ]
    paths = (
        sorted(set(editable_file_paths))
        if editable_file_paths is not None
        else []
    )
    for alternative in response_format["json_schema"]["schema"]["oneOf"]:
        action = alternative["properties"]["action"]["enum"][0]
        if action == "read":
            alternative["properties"]["path"]["enum"] = [repair_read_path]
        elif paths:
            alternative["properties"]["path"]["enum"] = paths
    return response_format

FORBIDDEN_COMMANDS = frozenset(
    {
        "bash",
        "cmd",
        "curl",
        "dd",
        "fish",
        "nc",
        "netcat",
        "ncat",
        "powershell",
        "rm",
        "rmdir",
        "scp",
        "sftp",
        "sh",
        "ssh",
        "telnet",
        "wget",
        "zsh",
    }
)
FORBIDDEN_GIT_COMMANDS = frozenset(
    {"apply", "checkout", "clean", "commit", "push", "reset", "restore", "stash"}
)
FORBIDDEN_INSTALL_COMMANDS = frozenset(
    {"add", "install", "publish", "uninstall", "upgrade"}
)


class AgentError(ValueError):
    """A deterministic sandbox or action-protocol failure."""


@dataclass(frozen=True)
class AgentGeneration:
    text: str
    completion_tokens: int | None
    reasoning_chars: int
    elapsed_ms: int
    response_chars: int = 0
    finish_reason: str | None = None
    http_status: int | None = None
    stream_bytes: int = 0
    event_count: int = 0
    final_content_bytes: int = 0
    reasoning_content_bytes: int = 0
    prompt_tokens: int | None = None
    total_tokens: int | None = None
    response_format_warning: bool = False
    generation_request_attempts: int = 1
    generation_token_cap: int = MAX_OUTPUT_TOKENS
    prefill_memory_retries: int = 0
    first_token_ms: int | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class AgentInteraction:
    assistant_content: str
    result_content: str
    metadata: str
    read_path: str | None = None
    read_sha256: str | None = None
    complete_read: bool = False

    @property
    def chars(self) -> int:
        return len(self.assistant_content) + len(self.result_content)


@dataclass(frozen=True)
class _FileReadSnapshot:
    text: str
    data: bytes
    sha256: str


def _truncate_context(value: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value
    marker = "\n[context truncated]\n"
    if limit <= len(marker):
        return marker[:limit]
    remaining = limit - len(marker)
    left = (remaining + 1) // 2
    right = remaining // 2
    suffix = value[-right:] if right else ""
    return value[:left] + marker + suffix


def _bounded_context_list(values: Iterable[str], limit: int) -> str:
    rendered = "\n".join(f"- {value}" for value in values) or "(none)"
    return _truncate_context(rendered, limit)


def _full_context_list(values: Iterable[str]) -> str:
    return "\n".join(f"- {value}" for value in values) or "(none)"


def _context_scalar(value: Any, limit: int = 240) -> str:
    if value is None:
        return "<none>"
    return _truncate_context(" ".join(str(value).split()), limit)


def _pinned_validation_failure(result: dict[str, Any]) -> str:
    """Keep concise compiler/test diagnostics after recent turns are compacted."""
    summary: dict[str, Any] = {
        key: result[key]
        for key in ("command", "returncode", "action")
        if key in result
    }
    diagnostic = re.compile(
        r"\b(error|failed|failure|assertion|exception|traceback|not defined|"
        r"not found|undefined|missing|compilation|expected:)\b",
        re.IGNORECASE,
    )
    for field in ("stderr", "stdout", "error"):
        value = result.get(field)
        if not isinstance(value, str) or not value:
            continue
        matching_lines = [line for line in value.splitlines() if diagnostic.search(line)]
        if matching_lines:
            summary[field] = "\n".join(matching_lines[-16:])
    if not any(field in summary for field in ("stderr", "stdout", "error")):
        summary["diagnostic"] = (
            "No concise compiler/test diagnostic was found in the retained output. "
            "Use the latest validation result in the recent conversation."
        )
    return _truncate_context(_protocol_result(summary), MAX_PINNED_FAILURE_CHARS)


def _build_agent_base_prompt(
    task: str,
    allow: Iterable[str],
    read_only: Iterable[str],
    allowed_commands: Iterable[str],
    validation_failure: str | None,
    validation_commands: Iterable[str] = (),
) -> str:
    task = _validate_task_text(task)
    allow = validate_string_list(
        list(allow),
        field="allow",
        max_items=MAX_ALLOW_SCOPES,
        count_code="TOO_MANY_ALLOW_SCOPES",
        item_kind="path",
        max_bytes=MAX_PATH_BYTES,
        max_chars=MAX_PATH_CHARS,
    )
    read_only = validate_string_list(
        list(read_only),
        field="read_only",
        max_items=MAX_READ_ONLY_SCOPES,
        count_code="TOO_MANY_READ_ONLY_SCOPES",
        item_kind="path",
        max_bytes=MAX_PATH_BYTES,
        max_chars=MAX_PATH_CHARS,
    )
    allowed_commands = validate_string_list(
        list(allowed_commands),
        field="allowed_commands",
        max_items=MAX_ALLOWED_COMMANDS,
        count_code="TOO_MANY_COMMANDS",
        item_kind="command",
        max_bytes=MAX_COMMAND_BYTES,
        max_chars=MAX_COMMAND_CHARS,
    )
    validation_commands = validate_string_list(
        list(validation_commands),
        field="validation_commands",
        max_items=MAX_VALIDATION_COMMANDS,
        count_code="TOO_MANY_VALIDATION_COMMANDS",
        item_kind="command",
        max_bytes=MAX_COMMAND_BYTES,
        max_chars=MAX_COMMAND_CHARS,
    )
    if validation_failure is not None:
        validation_failure = validate_text(
            validation_failure,
            field="validation_failure",
            max_bytes=MAX_VALIDATION_FAILURE_BYTES,
            max_chars=MAX_VALIDATION_FAILURE_CHARS,
            code="VALIDATION_FAILURE_TOO_LARGE",
        )
    sections = [
        "TASK:",
        task,
        "",
        "SANDBOX: isolated workspace; all paths are sandbox-relative",
        "",
        "WRITABLE ALLOWLIST:",
        _full_context_list(sorted(allow)),
    ]
    for title, values in (
        ("READ-ONLY CONTEXT:", sorted(read_only)),
        ("ALLOWED COMMANDS:", sorted(allowed_commands)),
        ("REQUIRED HOST VALIDATION COMMANDS:", sorted(validation_commands)),
    ):
        if values:
            sections.extend(
                ["", title, _full_context_list(values)]
            )
    if validation_failure:
        sections.extend(
            [
                "",
                "INITIAL EXTERNAL VALIDATION FAILURE (CURRENT VALIDATION FAILURE INPUT):",
                _truncate_context(
                    validation_failure.strip(), MAX_AGENT_VALIDATION_FAILURE_CHARS
                ),
            ]
        )
    sections.extend(["", "Perform the task with JSON actions. Do not output a diff."])
    prompt = "\n".join(sections)
    if len(prompt) > MAX_AGENT_BASE_CONTEXT_CHARS:
        raise InputLimitError(
            "MODEL_INPUT_TOO_LARGE",
            "agent_base_context",
            len(prompt),
            MAX_AGENT_BASE_CONTEXT_CHARS,
            "chars",
        )
    return ensure_model_input(prompt, field="agent_base_context")


def _interaction_metadata(
    action: dict[str, Any] | None, result: dict[str, Any]
) -> str:
    if action is None:
        return f"protocol_error error={_context_scalar(result.get('error'))}"

    action_name = action.get("action", "unknown")
    path = result.get("path", action.get("path"))
    if action_name == "read":
        content = result.get("content")
        return f"read path={_context_scalar(path)} chars={len(content) if isinstance(content, str) else 0}"
    if action_name == "grep":
        matches = result.get("matches")
        files_scanned = result.get("files_scanned")
        files_skipped = result.get("files_skipped")
        truncation_reason = result.get("truncation_reason")
        return (
            f"grep paths={_context_scalar(action.get('paths', []))} query_chars="
            f"{len(action.get('query', '')) if isinstance(action.get('query'), str) else 0} "
            f"matches={len(matches) if isinstance(matches, list) else 0} "
            f"files_scanned={files_scanned} files_skipped={files_skipped} "
            f"truncated={bool(result.get('truncated'))} "
            f"truncation_reason={_context_scalar(truncation_reason)}"
        )
    if action_name == "run":
        changed_paths = result.get("changed_paths")
        return (
            f"run command={_context_scalar(action.get('command'))} "
            f"returncode={result.get('returncode')} "
            f"changed_paths={_context_scalar(changed_paths)} "
            f"stdout_chars={len(result.get('stdout', '')) if isinstance(result.get('stdout'), str) else 0} "
            f"stderr_chars={len(result.get('stderr', '')) if isinstance(result.get('stderr'), str) else 0}"
        )
    if action_name == "validation":
        return (
            f"validation command={_context_scalar(result.get('command'))} "
            f"returncode={result.get('returncode')} "
            f"stdout_chars={len(result.get('stdout', '')) if isinstance(result.get('stdout'), str) else 0} "
            f"stderr_chars={len(result.get('stderr', '')) if isinstance(result.get('stderr'), str) else 0}"
        )
    if action_name == "replace":
        return f"replace path={_context_scalar(path)} ok={bool(result.get('ok'))} replaced={result.get('replaced', 0)}"
    if action_name == "write":
        return f"write path={_context_scalar(path)} ok={bool(result.get('ok'))} bytes={result.get('bytes', 0)}"
    return (
        f"action={_context_scalar(action_name)} ok={bool(result.get('ok'))} "
        f"error={_context_scalar(result.get('error'))}"
    )


def _compact_assistant_action(content: str) -> str:
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        return '{"action":"invalid"}'
    if not isinstance(value, dict):
        return '{"action":"invalid"}'
    return json.dumps(
        {"action": value.get("action", "unknown")},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _compact_result_json(content: str, limit: int) -> str:
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        return json.dumps(
            {"ok": False, "context_truncated": True},
            ensure_ascii=False,
            separators=(",", ":"),
        )
    if not isinstance(value, dict):
        value = {"ok": False, "context_truncated": True}
    compact = dict(value)
    compact["context_truncated"] = True
    large_fields = ("content", "matches", "stdout", "stderr", "error")
    for field in large_fields:
        field_value = compact.get(field)
        if isinstance(field_value, str):
            compact[field] = _truncate_context(field_value, max(0, limit // 2))
        elif isinstance(field_value, list):
            compact[field] = field_value[: max(0, limit // 200)]
    encoded = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    if len(encoded) <= limit:
        return encoded
    for field in large_fields:
        compact.pop(field, None)
        encoded = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        if len(encoded) <= limit:
            return encoded
    return json.dumps(
        {
            key: compact[key]
            for key in ("ok", "action", "path", "returncode", "context_truncated")
            if key in compact
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


class AgentConversation:
    """Bounded model context; authorization remains in SandboxAgent."""

    def __init__(
        self,
        task: str,
        allow: Iterable[str],
        read_only: Iterable[str],
        allowed_commands: Iterable[str],
        validation_failure: str | None,
        validation_commands: Iterable[str] = (),
        max_actions: int = MAX_AGENT_ACTIONS,
    ) -> None:
        self.base_prompt = _build_agent_base_prompt(
            task,
            allow,
            read_only,
            allowed_commands,
            validation_failure,
            validation_commands,
        )
        self._recent: list[AgentInteraction] = []
        self._state_events: list[str] = []
        self._files_read: tuple[str, ...] = ()
        self._files_changed: tuple[str, ...] = ()
        self._actions_completed = 0
        self._protocol_errors = 0
        self._last_command = "(none)"
        self._last_edit_summary: str | None = None
        self._last_validation_failure: str | None = None
        self._dropped_interactions = 0
        self._history_compacted = False
        self._deduplicated_reads = 0
        self._deduplicated_read_chars = 0
        self._pinned_reads: dict[str, tuple[str, str]] = {}
        self._pinned_read_references = 0
        self._max_actions = max_actions

    @staticmethod
    def _full_read_identity(
        action: dict[str, Any] | None, result: dict[str, Any]
    ) -> tuple[str, str] | None:
        if (
            action is None
            or action.get("action") != "read"
            or action.get("start_line", 1) != 1
            or action.get("end_line") is not None
            or result.get("ok") is not True
            or result.get("action") != "read"
            or result.get("context_truncated") is True
        ):
            return None
        path = result.get("path")
        content = result.get("content")
        if (
            not isinstance(path, str)
            or not path
            or not isinstance(content, str)
            or len(content) > MAX_READ_CHARS
        ):
            return None
        return path, hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _has_retained_full_read(self, path: str, sha256: str) -> bool:
        for interaction in self._recent:
            if (
                not interaction.complete_read
                or interaction.read_path != path
                or interaction.read_sha256 != sha256
            ):
                continue
            try:
                result = json.loads(interaction.result_content)
            except json.JSONDecodeError:
                continue
            content = result.get("content") if isinstance(result, dict) else None
            if (
                isinstance(content, str)
                and result.get("context_truncated") is not True
                and hashlib.sha256(content.encode("utf-8")).hexdigest() == sha256
            ):
                return True
        return False

    def _can_append_without_trimming(
        self, assistant_content: str, result_content: str
    ) -> bool:
        return (
            len(self._recent) < MAX_AGENT_RECENT_INTERACTIONS
            and sum(item.chars for item in self._recent)
            + len(assistant_content)
            + len(result_content)
            <= MAX_AGENT_RECENT_CHARS
        )

    def record(
        self,
        assistant_content: str,
        action: dict[str, Any] | None,
        result: dict[str, Any],
        *,
        files_read: Iterable[str],
        files_changed: Iterable[str],
        actions_completed: int,
        protocol_errors: int,
    ) -> None:
        result_content = _protocol_result(result)
        metadata = _interaction_metadata(action, result)
        read_identity = self._full_read_identity(action, result)
        complete_read = read_identity is not None
        read_path, read_sha256 = read_identity or (None, None)
        action_name = action.get("action") if isinstance(action, dict) else None
        if action_name in {"replace", "write"} and result.get("ok") is True:
            self._last_edit_summary = metadata
        elif (
            action_name == "run"
            and result.get("ok") is True
            and result.get("changed_paths")
        ):
            self._last_edit_summary = metadata
        post_edit_validation = result.get("post_edit_validation")
        if isinstance(post_edit_validation, dict):
            if post_edit_validation.get("ok") is True:
                self._last_validation_failure = None
            else:
                self._last_validation_failure = _pinned_validation_failure(
                    post_edit_validation
                )
        elif action_name in {"run", "validation"}:
            if result.get("ok") is True:
                if action_name == "validation":
                    self._last_validation_failure = None
            else:
                self._last_validation_failure = _pinned_validation_failure(result)
        if result.get("ok") is True and action_name in {"replace", "write"}:
            changed_path = result.get("path") or (
                action.get("path") if isinstance(action, dict) else None
            )
            if isinstance(changed_path, str):
                self._pinned_reads.pop(changed_path, None)
            else:
                self._pinned_reads.clear()
        elif result.get("ok") is True and action_name == "run":
            changed_paths = result.get("changed_paths")
            if isinstance(changed_paths, list):
                for changed_path in changed_paths:
                    if isinstance(changed_path, str):
                        self._pinned_reads.pop(changed_path, None)
            else:
                # Without a reported write set, cached source evidence may be stale.
                self._pinned_reads.clear()

        pinned_read_was_available = bool(
            read_identity is not None
            and self._pinned_reads.get(read_identity[0], (None, None))[0]
            == read_identity[1]
        )
        if read_identity is not None:
            pinned_path, pinned_sha256 = read_identity
            content = result.get("content")
            self._pinned_reads.pop(pinned_path, None)
            if (
                isinstance(content, str)
                and MIN_PINNED_READ_CHARS <= len(content)
                and len(content) <= MAX_AGENT_PINNED_READ_CHARS
            ):
                self._pinned_reads[pinned_path] = (pinned_sha256, content)
                while (
                    len(self._pinned_reads) > MAX_AGENT_PINNED_READ_FILES
                    or sum(
                        len(item[1]) for item in self._pinned_reads.values()
                    )
                    > MAX_AGENT_PINNED_READ_CHARS
                ):
                    oldest_path = next(iter(self._pinned_reads))
                    self._pinned_reads.pop(oldest_path)

        pinned_read_matches = bool(
            read_identity is not None
            and self._pinned_reads.get(read_identity[0], (None, None))[0]
            == read_identity[1]
        )
        retained_full_read = bool(
            read_identity is not None
            and self._has_retained_full_read(*read_identity)
        )
        retained_read_fits = bool(
            retained_full_read
            and self._can_append_without_trimming(
                assistant_content, result_content
            )
        )
        if (
            read_identity is not None
            and (pinned_read_matches or retained_read_fits)
        ):
            reference = {
                "ok": True,
                "action": "read",
                "path": read_path,
                "content_reused": True,
                "sha256": read_sha256,
                "content": "The complete file content is retained in the pinned read context above."
                if pinned_read_matches
                else (
                    "Unchanged from the complete read for this path already "
                    "present earlier in the retained conversation; refer to "
                    "that content instead of expecting a second copy here."
                ),
            }
            reference_content = _protocol_result(reference)
            if pinned_read_was_available or retained_full_read:
                self._deduplicated_reads += 1
                self._deduplicated_read_chars += max(
                    0, len(result_content) - len(reference_content)
                )
            else:
                self._pinned_read_references += 1
            result_content = reference_content
        self._recent.append(
            AgentInteraction(
                assistant_content,
                result_content,
                metadata,
                read_path,
                read_sha256,
                complete_read,
            )
        )
        self._state_events.append(metadata)
        if action is not None and action.get("action") == "run":
            self._last_command = metadata
        self._files_read = tuple(sorted(set(files_read)))
        self._files_changed = tuple(sorted(set(files_changed)))
        self._actions_completed = actions_completed
        self._protocol_errors = protocol_errors
        self._trim_state_events()
        self._trim_recent()

    def _trim_state_events(self) -> None:
        while (
            len(self._state_events) > MAX_AGENT_STATE_EVENTS
            or len("\n".join(self._state_events)) > MAX_AGENT_STATE_SUMMARY_CHARS
        ):
            self._state_events.pop(0)

    def _fit_last_interaction(self, interaction: AgentInteraction) -> AgentInteraction:
        assistant = _compact_assistant_action(interaction.assistant_content)
        available = max(1, MAX_AGENT_RECENT_CHARS - len(assistant))
        result = _compact_result_json(interaction.result_content, available)
        return AgentInteraction(
            assistant,
            result,
            interaction.metadata,
            interaction.read_path,
            interaction.read_sha256,
            interaction.complete_read,
        )

    def _trim_recent(self) -> None:
        while len(self._recent) > MAX_AGENT_RECENT_INTERACTIONS:
            self._recent.pop(0)
            self._dropped_interactions += 1
            self._history_compacted = True
        while sum(item.chars for item in self._recent) > MAX_AGENT_RECENT_CHARS:
            if len(self._recent) > 1:
                self._recent.pop(0)
                self._dropped_interactions += 1
                self._history_compacted = True
                continue
            fitted = self._fit_last_interaction(self._recent[0])
            self._recent[0] = fitted
            self._history_compacted = True
            break

    def _state_prompt(self) -> str:
        return _truncate_context(
            "\n".join(
                [
                    "COMPACT STATE (metadata only; authorization remains host-side):",
                    "Pinned reads may be omitted for the context budget; reread if absent.",
                    f"actions_completed={self._actions_completed}",
                    f"action_limit={self._max_actions}",
                    f"actions_remaining={max(0, self._max_actions - self._actions_completed)}",
                    f"protocol_errors={self._protocol_errors}",
                    f"last_command={self._last_command}",
                    "last_interaction:",
                    self._state_events[-1] if self._state_events else "(none)",
                    "fully_observed_files:",
                    _bounded_context_list(
                        self._files_read, MAX_AGENT_CONTEXT_LIST_CHARS
                    ),
                    "files_changed:",
                    _bounded_context_list(
                        self._files_changed, MAX_AGENT_CONTEXT_LIST_CHARS
                    ),
                    "older_interaction_metadata:",
                    _bounded_context_list(
                        self._state_events, MAX_AGENT_STATE_SUMMARY_CHARS
                    ),
                    "last_validation_failure:",
                    self._last_validation_failure or "(none)",
                    "last_edit_summary:",
                    self._last_edit_summary or "(none)",
                ]
            ),
            MAX_AGENT_STATE_SUMMARY_CHARS,
        )

    def snapshot(
        self, *, required_instruction: str | None = None
    ) -> tuple[list[dict[str, str]], dict[str, int | bool]]:
        messages = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": self.base_prompt},
        ]
        state_content = self._state_prompt()
        instruction_chars = len(required_instruction or "")
        available = MAX_AGENT_HISTORY_CHARS - AGENT_OUTPUT_RESERVE_CHARS
        fixed_chars = (
            sum(len(message["content"]) for message in messages)
            + len(state_content) + instruction_chars
        )
        while self._recent and fixed_chars + sum(item.chars for item in self._recent) > available:
            self._recent.pop(0)
            self._dropped_interactions += 1
            self._history_compacted = True
        recent_chars = sum(item.chars for item in self._recent)
        if fixed_chars + recent_chars > available:
            raise AgentError("AGENT_CONTEXT_BUDGET_EXCEEDED: required context and output reserve exceed the limit")
        pinned_read_chars = 0
        pinned_message_chars = 0
        current_chars = sum(len(message["content"]) for message in messages)
        pinned_messages: list[dict[str, str]] = []
        for path, (sha256, content) in reversed(
            tuple(self._pinned_reads.items())
        ):
            pinned_message = (
                "PINNED COMPLETE READ (unchanged since it was read; use this "
                f"content instead of rereading): path={path} sha256={sha256}\n"
                f"{content}"
            )
            if (
                current_chars
                + len(state_content)
                + recent_chars
                + instruction_chars
                + pinned_message_chars
                + len(pinned_message)
                <= available
            ):
                pinned_messages.append(
                    {"role": "user", "content": pinned_message}
                )
                pinned_read_chars += len(content)
                pinned_message_chars += len(pinned_message)
        messages.extend(reversed(pinned_messages))
        messages.append({"role": "user", "content": state_content})
        for interaction in self._recent:
            messages.extend(
                [
                    {"role": "assistant", "content": interaction.assistant_content},
                    {"role": "user", "content": interaction.result_content},
                ]
            )
        if required_instruction is not None:
            messages.append({"role": "user", "content": required_instruction})
        joined_messages = "\n".join(message["content"] for message in messages)
        history_chars = len(joined_messages)
        if history_chars + AGENT_OUTPUT_RESERVE_CHARS > MAX_AGENT_HISTORY_CHARS:
            raise AgentError("AGENT_CONTEXT_BUDGET_EXCEEDED: output reserve exceeds the limit")
        ensure_model_input(
            joined_messages + "x" * AGENT_OUTPUT_RESERVE_CHARS,
            field="agent_model_input",
        )
        return messages, {
            "history_interactions": len(self._recent),
            "history_chars": history_chars,
            "history_compacted": self._history_compacted,
            "history_dropped_interactions": self._dropped_interactions,
            "deduplicated_reads": self._deduplicated_reads,
            "deduplicated_read_chars": self._deduplicated_read_chars,
            "pinned_read_references": self._pinned_read_references,
            "pinned_read_chars": pinned_read_chars,
        }


class ActionProgressGuard:
    """Detect repeated identical actions that return the same result."""

    def __init__(self) -> None:
        self._recent_fingerprints: list[str] = []
        self._failed_edit_fingerprints: set[str] = set()
        self.repeated_actions = 0
        self.discovery_actions = 0
        self.failure_pending = False

    @staticmethod
    def _edit_fingerprint(action: dict[str, Any]) -> str:
        return hashlib.sha256(
            json.dumps(
                action,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    def is_previously_failed_edit(self, action: dict[str, Any]) -> bool:
        return (
            action.get("action") in {"replace", "write"}
            and self._edit_fingerprint(action) in self._failed_edit_fingerprints
        )

    def allow_new_evidence(self) -> None:
        """Start a fresh repeat window after an action needs source refresh."""
        self._recent_fingerprints.clear()

    def observe(
        self,
        action: dict[str, Any],
        result: dict[str, Any],
        *,
        mutation_occurred: bool,
    ) -> int:
        if mutation_occurred:
            self._recent_fingerprints.clear()
            self.discovery_actions = 0
            post_edit = result.get("post_edit_validation")
            failed_post_edit = (
                isinstance(post_edit, dict) and post_edit.get("ok") is False
            )
            if failed_post_edit and action.get("action") in {"replace", "write"}:
                self._failed_edit_fingerprints.add(self._edit_fingerprint(action))
            self.failure_pending = failed_post_edit
            return 0

        action_name = action.get("action")
        if action_name in {"read", "grep"}:
            self.discovery_actions += 1
        elif action_name == "run":
            if result.get("ok") is True:
                self.discovery_actions = 0
            else:
                # A failed test is useful feedback, but repeating exploration
                # after it must still consume the bounded no-progress budget.
                self.discovery_actions += 1
                self.failure_pending = True
        if self.discovery_actions > MAX_DISCOVERY_ACTIONS_WITHOUT_PROGRESS:
            raise RuntimeError(
                "AGENT_DISCOVERY_LIMIT: read/grep and failed run actions "
                f"exceeded {MAX_DISCOVERY_ACTIONS_WITHOUT_PROGRESS} "
                "without a code mutation or successful allowlisted command"
            )

        fingerprint_action = (
            {"action": "done"} if action_name == "done" else action
        )
        fingerprint_result = result
        if action_name == "run":
            # Test runners often include changing durations or progress text.
            # Repeating the same failing command without a code mutation is
            # still the same failed attempt even when that noise differs.
            fingerprint_result = {
                "ok": result.get("ok"),
                "returncode": result.get("returncode"),
            }
        fingerprint = hashlib.sha256(
            json.dumps(
                {"action": fingerprint_action, "result": fingerprint_result},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self._recent_fingerprints.append(fingerprint)
        if len(self._recent_fingerprints) > ACTION_REPEAT_WINDOW:
            self._recent_fingerprints.pop(0)
        repeat_count = self._recent_fingerprints.count(fingerprint)
        if repeat_count > 1:
            self.repeated_actions += 1
        if repeat_count >= MAX_IDENTICAL_ACTION_REPEATS:
            action_name = action.get("action", "unknown")
            raise RuntimeError(
                "AGENT_REPEATED_ACTION_LIMIT: identical "
                f"{action_name} action returned the same result "
                f"{repeat_count} times without a file mutation"
            )
        return repeat_count


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class CommandPathScope:
    """A canonical project path granted to a command sandbox."""

    path: Path
    is_directory: bool


@dataclass(frozen=True)
class CommandAccessPolicy:
    """Explicit project and scratch authority for one command invocation."""

    readable_paths: tuple[CommandPathScope, ...]
    writable_paths: tuple[CommandPathScope, ...]
    scratch_path: Path
    validation: bool
    loopback_ports: tuple[int, ...] = ()
    loopback: bool = False
    loopback_deny_ports: tuple[int, ...] = ()


@dataclass(frozen=True)
class _CommandPathSnapshot:
    kind: str
    digest: str | None = None
    content: bytes | None = None
    symlink_target: str | None = None


@dataclass(frozen=True)
class AgentResult:
    status: str
    actions: int
    files_changed: list[str]
    model_calls: int
    completion_tokens: int | None
    reasoning_chars: int
    elapsed_ms: int
    read_bytes: int
    write_bytes: int
    validated: bool = False
    validation_commands: int = 0
    validation_failures: int = 0
    validation_rounds: int = 0
    prompt_tokens: int | None = None
    total_tokens: int | None = None
    model: str | None = None
    repeated_actions: int = 0
    discovery_actions: int = 0
    protocol_errors: int = 0
    response_format_warnings: int = 0
    generation_request_attempts: int = 0
    prefill_memory_retries: int = 0
    post_edit_validation_runs: int = 0
    post_edit_validation_failures: int = 0
    rollback_count: int = 0
    last_stage: str = "DONE"
    resumable: bool = False
    first_token_ms: int | None = None
    reasoning_tokens: int | None = None
    response_parse_errors: int = 0
    file_edit_actions: int = 0
    repair_count: int = 0
    max_actions: int | None = None
    action_limit_usage: float | None = None
    failure_kind: str | None = None
    failure_reason: str | None = None
    host_validation_status: str | None = None
    last_host_validation: list[dict[str, Any]] | None = None
    task_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "actions": self.actions,
            "files_changed": self.files_changed,
            "model_calls": self.model_calls,
            "completion_tokens": self.completion_tokens,
            "prompt_tokens": self.prompt_tokens,
            "total_tokens": self.total_tokens,
            "model": self.model,
            "repeated_actions": self.repeated_actions,
            "discovery_actions": self.discovery_actions,
            "protocol_errors": self.protocol_errors,
            "response_format_warnings": self.response_format_warnings,
            "generation_request_attempts": self.generation_request_attempts,
            "prefill_memory_retries": self.prefill_memory_retries,
            "post_edit_validation_runs": self.post_edit_validation_runs,
            "post_edit_validation_failures": self.post_edit_validation_failures,
            "rollback_count": self.rollback_count,
            "file_edit_actions": self.file_edit_actions,
            "repair_count": self.repair_count,
            "max_actions": self.max_actions,
            "action_limit_usage": self.action_limit_usage,
            "failure_kind": self.failure_kind,
            "failure_reason": self.failure_reason,
            "host_validation_status": self.host_validation_status,
            "last_host_validation": self.last_host_validation,
            "task_id": self.task_id,
            "reasoning_chars": self.reasoning_chars,
            "elapsed_ms": self.elapsed_ms,
            "read_bytes": self.read_bytes,
            "write_bytes": self.write_bytes,
            "validated": self.validated,
            "validation_commands": self.validation_commands,
            "validation_failures": self.validation_failures,
            "validation_rounds": self.validation_rounds,
            "last_stage": self.last_stage,
            "resumable": self.resumable,
            "first_token_ms": self.first_token_ms,
            "reasoning_tokens": self.reasoning_tokens,
            "response_parse_errors": self.response_parse_errors,
        }


class AgentExecutionFailure(RuntimeError):
    """Execution failure that retains its host-observed metrics and status."""

    def __init__(self, message: str, result: AgentResult) -> None:
        super().__init__(message)
        self.result = result


def _relative_path(value: Any, *, field: str = "path") -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise AgentError(f"{field} must be a non-empty relative path")
    try:
        validate_text(
            value,
            field=field,
            max_bytes=MAX_PATH_BYTES,
            max_chars=MAX_PATH_CHARS,
            code="PATH_TOO_LONG",
        )
    except InputLimitError as exc:
        raise AgentError(str(exc)) from exc
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise AgentError(f"{field} must stay inside the sandbox")
    normalized = path.as_posix()
    if normalized in {"", "."}:
        raise AgentError(f"{field} must name a sandbox path")
    return normalized


def _within(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def _canonical_relative(
    root: Path,
    resolved: Path,
    *,
    original: str,
    reject_forbidden: bool = True,
) -> str:
    if not _within(root, resolved):
        raise AgentError(f"path escapes sandbox: {original}")
    canonical = resolved.relative_to(root).as_posix()
    if reject_forbidden and _is_forbidden_path(canonical):
        raise AgentError(f"forbidden path: {original}")
    return canonical


def _declared_scope(root: Path, value: str) -> tuple[str, bool]:
    relative = _relative_path(value)
    if _is_forbidden_path(relative):
        raise AgentError(f"forbidden path: {relative}")
    candidate = root / relative
    try:
        resolved = candidate.resolve(strict=True)
        is_directory = resolved.is_dir()
    except FileNotFoundError:
        is_directory = False
        parent = candidate.parent.resolve(strict=True)
        resolved = parent / candidate.name
    except RuntimeError as exc:
        raise AgentError(f"invalid symlink path: {relative}") from exc
    canonical = _canonical_relative(root, resolved, original=relative)
    # Scopes are canonical so a lexical path inside an allowed directory
    # cannot use an intra-sandbox symlink to reach another directory.
    return canonical, is_directory


class SandboxAgent:
    """Execute validated agent actions inside an explicit sandbox."""

    def __init__(
        self,
        sandbox: str | Path,
        allow: Iterable[str],
        *,
        read_only: Iterable[str] = (),
        allowed_commands: Iterable[str] = (),
        validation_read_paths: Iterable[str] = (),
        validation_output_paths: Iterable[str] = (),
        _validation_loopback_ports: tuple[int, ...] = (),
        _validation_loopback: bool = False,
        _validation_loopback_deny_ports: tuple[int, ...] = (),
    ) -> None:
        root = Path(sandbox).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise AgentError("sandbox must resolve to a directory")
        self.root = root
        validation_tcp_policy(
            _validation_loopback, _validation_loopback_ports, _validation_loopback_deny_ports
        )
        self._validation_loopback_ports = tuple(_validation_loopback_ports)
        self._validation_loopback_deny_ports = tuple(_validation_loopback_deny_ports)
        self._validation_loopback = _validation_loopback
        self.writable_scopes = tuple(
            _declared_scope(root, value) for value in allow
        )
        self.readable_scopes = self.writable_scopes + tuple(
            _declared_scope(root, value) for value in read_only
        )
        validation_reads: list[tuple[str, bool]] = []
        for value in validation_read_paths:
            relative, is_directory = _declared_scope(root, value)
            if not (root / relative).exists():
                raise AgentError("validation read paths must already exist")
            validation_reads.append((relative, is_directory))
        self.validation_read_scopes = self._initial_command_scope_paths(
            tuple(validation_reads)
        )
        validation_outputs: list[tuple[str, bool]] = []
        for value in validation_output_paths:
            relative, is_directory = _declared_scope(root, value)
            if not is_directory:
                raise AgentError(
                    "validation output paths must name existing directories"
                )
            validation_outputs.append((relative, is_directory))
        source_scopes = self.writable_scopes + self.readable_scopes
        for output_path, _is_directory in validation_outputs:
            for source_path, source_is_directory in source_scopes:
                if (
                    output_path == source_path
                    or (
                        source_is_directory
                        and Path(output_path).parts[: len(Path(source_path).parts)]
                        == Path(source_path).parts
                    )
                    or (
                        Path(output_path).parts[: len(Path(source_path).parts)]
                        == Path(source_path).parts
                    )
                    or (
                        Path(source_path).parts[: len(Path(output_path).parts)]
                        == Path(output_path).parts
                    )
                ):
                    raise AgentError(
                        "validation output paths must not overlap declared source scopes"
                    )
        self.validation_output_scopes = self._initial_command_scope_paths(
            tuple(validation_outputs)
        )
        if not self.writable_scopes:
            raise AgentError("at least one --allow path is required")
        self._writable_command_scopes = self._initial_command_scope_paths(
            self.writable_scopes
        )
        self._readable_command_scopes = self._initial_command_scope_paths(
            self.readable_scopes
        )
        self.allowed_commands = tuple(
            self._parse_allowed_command(command) for command in allowed_commands
        )
        # This is authorization state, not conversation state.  The digest is
        # of the raw bytes returned by a complete explicit read.
        self.fully_observed_files: dict[str, str] = {}
        self.changed_paths: set[str] = set()
        self.read_bytes = 0
        self.write_bytes = 0
        self.mutation_generation = 0
        self.rollback_count = 0

    @staticmethod
    def _parse_allowed_command(command: str) -> tuple[str, ...]:
        if not isinstance(command, str) or not command.strip():
            raise AgentError("allowed commands must be non-empty strings")
        return _parse_command(command)

    def _scope_allows(
        self,
        relative: str,
        scopes: tuple[tuple[str, bool], ...],
    ) -> bool:
        candidate = Path(relative).parts
        for scope, is_directory in scopes:
            scope_parts = Path(scope).parts
            if relative == scope:
                return True
            if is_directory and candidate[: len(scope_parts)] == scope_parts:
                return True
        return False

    def _resolve(
        self,
        relative_value: Any,
        *,
        writable: bool = False,
        readable: bool = False,
        must_exist: bool = False,
    ) -> tuple[str, Path]:
        relative = _relative_path(relative_value)
        if _is_forbidden_path(relative):
            raise AgentError(f"forbidden path: {relative}")
        scopes = self.writable_scopes if writable else self.readable_scopes
        candidate = self.root / relative
        try:
            if must_exist:
                resolved = candidate.resolve(strict=True)
            else:
                try:
                    resolved = candidate.resolve(strict=True)
                except FileNotFoundError:
                    resolved = candidate.parent.resolve(strict=True) / candidate.name
        except (FileNotFoundError, RuntimeError) as exc:
            raise AgentError(f"invalid sandbox path: {relative}") from exc
        canonical = _canonical_relative(
            self.root, resolved, original=relative
        )
        if not self._scope_allows(canonical, scopes):
            scope_name = "writable" if writable else "readable"
            raise AgentError(
                f"resolved path is not in the {scope_name} allowlist: {relative}"
            )
        if must_exist and not resolved.exists():
            raise AgentError(f"path does not exist: {relative}")
        return relative, resolved

    def _canonical_identity(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError as exc:
            raise AgentError(f"path escapes sandbox: {path}") from exc

    def _read_file(
        self,
        relative: str,
        path: Path,
        *,
        max_bytes: int = MAX_READ_BYTES,
        limit_label: str = "read",
    ) -> _FileReadSnapshot:
        if not path.is_file():
            raise AgentError(f"path is not a regular file: {relative}")
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise AgentError(f"could not stat file: {relative}") from exc
        if size > max_bytes:
            raise AgentError(f"file exceeds {limit_label} limit: {relative}")
        try:
            data = read_bounded_file(
                path,
                max_bytes,
                field="sandbox file",
                code="FILE_TOO_LARGE",
            )
        except InputLimitError as exc:
            raise AgentError(str(exc)) from exc
        except OSError as exc:
            raise AgentError(f"could not read UTF-8 file: {relative}") from exc
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AgentError(f"could not read UTF-8 file: {relative}") from exc
        if b"\x00" in data:
            raise AgentError(f"binary file rejected: {relative}")
        self.read_bytes += len(data)
        return _FileReadSnapshot(
            text=text,
            data=data,
            sha256=hashlib.sha256(data).hexdigest(),
        )

    def _read_text(self, relative: str, path: Path) -> str:
        """Read text without changing full-observation authorization state."""
        return self._read_file(relative, path).text

    def _invalidate_all_observations(self) -> None:
        # Option A: every successful mutation invalidates every observation.
        # This is deliberately stricter than refreshing the edited file only.
        self.fully_observed_files.clear()

    def _current_sha256(self, relative: str, path: Path) -> str:
        try:
            if not path.is_file():
                raise OSError("not a regular file")
            if path.stat().st_size > MAX_READ_BYTES:
                raise OSError("file exceeds observation size")
            data = read_bounded_file(
                path,
                MAX_READ_BYTES,
                field="sandbox observation",
                code="FILE_TOO_LARGE",
            )
        except InputLimitError as exc:
            raise OSError("file exceeds observation size") from exc
        except OSError as exc:
            raise AgentError(f"file changed since it was read: {relative}") from exc
        return hashlib.sha256(data).hexdigest()

    def _atomic_write(self, relative: str, path: Path, content: str) -> None:
        data = content.encode("utf-8")
        if len(data) > MAX_WRITE_BYTES:
            raise AgentError(f"write exceeds byte limit: {relative}")
        if not content:
            raise AgentError("empty writes are rejected")
        parent = path.parent
        if not parent.is_dir():
            raise AgentError(f"parent directory does not exist: {relative}")
        old_mode: int | None = None
        if path.exists():
            if not path.is_file():
                raise AgentError(f"path is not a regular file: {relative}")
            old_mode = stat.S_IMODE(path.stat().st_mode)
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=parent,
                prefix=f".{path.name}.qwen-",
                delete=False,
            ) as temporary:
                temporary_name = temporary.name
                temporary.write(data)
                temporary.flush()
                os.fsync(temporary.fileno())
            if old_mode is not None:
                os.chmod(temporary_name, old_mode)
            os.replace(temporary_name, path)
        except OSError as exc:
            raise AgentError(f"atomic write failed: {relative}") from exc
        finally:
            if temporary_name is not None:
                try:
                    Path(temporary_name).unlink(missing_ok=True)
                except OSError:
                    pass
        self._invalidate_all_observations()
        self.changed_paths.add(relative)
        self.write_bytes += len(data)
        self.mutation_generation += 1

    def _read_large_file_range(
        self, relative: str, path: Path, start: int, end: int | None
    ) -> str:
        """Read a bounded line range from an oversized UTF-8 text file."""
        selected: list[str] = []
        selected_bytes = 0
        selected_chars = 0
        scanned_bytes = 0
        line_number = 0
        last_selected_newline = False
        try:
            stream = path.open("rb")
        except OSError as exc:
            raise AgentError(f"could not read UTF-8 file: {relative}") from exc

        with stream:
            while True:
                raw_line = stream.readline(MAX_READ_BYTES + 1)
                if not raw_line:
                    break
                line_number += 1
                scanned_bytes += len(raw_line)
                self.read_bytes += len(raw_line)
                if scanned_bytes > MAX_RANGE_READ_SCAN_BYTES:
                    raise AgentError(
                        f"line range scan exceeds byte limit: {relative}; use grep "
                        "to locate a narrower range"
                    )

                if end is not None and line_number > end:
                    break
                is_selected = line_number >= start and (
                    end is None or line_number <= end
                )
                if len(raw_line) > MAX_READ_BYTES:
                    if is_selected:
                        raise AgentError(
                            f"selected line exceeds read limit: {relative}:{line_number}"
                        )
                    while raw_line and not raw_line.endswith(b"\n"):
                        raw_line = stream.readline(MAX_READ_BYTES + 1)
                        if not raw_line:
                            break
                        scanned_bytes += len(raw_line)
                        self.read_bytes += len(raw_line)
                        if scanned_bytes > MAX_RANGE_READ_SCAN_BYTES:
                            raise AgentError(
                                f"line range scan exceeds byte limit: {relative}; "
                                "use grep to locate a narrower range"
                            )
                    if end is not None and line_number >= end:
                        break
                    continue

                if line_number < start:
                    continue
                if end is not None and line_number > end:
                    break
                if b"\x00" in raw_line:
                    raise AgentError(f"binary file rejected: {relative}")
                try:
                    text_line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise AgentError(f"could not read UTF-8 file: {relative}") from exc
                ended_with_newline = text_line.endswith("\n")
                if ended_with_newline:
                    text_line = text_line[:-1]
                    if text_line.endswith("\r"):
                        text_line = text_line[:-1]
                elif text_line.endswith("\r"):
                    text_line = text_line[:-1]

                separator_size = 1 if selected else 0
                line_bytes = len(text_line.encode("utf-8"))
                next_bytes = selected_bytes + line_bytes + separator_size
                next_chars = selected_chars + len(text_line) + separator_size
                if next_bytes > MAX_READ_BYTES or next_chars > MAX_READ_CHARS:
                    raise AgentError(
                        f"line range exceeds read response limit: {relative}; "
                        "request a narrower range"
                    )
                selected.append(text_line)
                selected_bytes = next_bytes
                selected_chars = next_chars
                last_selected_newline = ended_with_newline
                if end is not None and line_number >= end:
                    break

        content = "\n".join(selected)
        if end is None and selected and last_selected_newline:
            if selected_bytes + 1 > MAX_READ_BYTES or selected_chars + 1 > MAX_READ_CHARS:
                raise AgentError(
                    f"line range exceeds read response limit: {relative}; "
                    "request a narrower range"
                )
            content += "\n"
        return content

    def _read_action(self, action: dict[str, Any]) -> dict[str, Any]:
        relative, path = self._resolve(
            action.get("path"), readable=True, must_exist=True
        )
        canonical = self._canonical_identity(path)
        start = action.get("start_line", 1)
        end = action.get("end_line")
        if isinstance(start, bool) or not isinstance(start, int) or start < 1:
            raise AgentError("start_line must be a positive integer")
        if end is not None and (
            isinstance(end, bool) or not isinstance(end, int) or end < start
        ):
            raise AgentError("end_line must be an integer after start_line")
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise AgentError(f"could not stat file: {relative}") from exc
        if size > MAX_READ_BYTES:
            if start == 1 and end is None:
                raise AgentError(
                    f"file exceeds read limit: {relative}; use start_line/end_line "
                    "or grep to inspect a bounded portion"
                )
            content = self._read_large_file_range(relative, path, start, end)
            self.fully_observed_files.pop(canonical, None)
            return {
                "ok": True,
                "action": "read",
                "path": relative,
                "content": content,
            }

        snapshot = self._read_file(relative, path)
        text = snapshot.text
        if start == 1 and end is None:
            content = text
        else:
            lines = text.splitlines()
            selected = lines[start - 1 : end]
            content = "\n".join(selected)
            if selected and text.endswith("\n") and end is None:
                content += "\n"
        complete = True
        if len(content) > MAX_READ_CHARS:
            content = content[:MAX_READ_CHARS] + "\n[truncated]"
            complete = False
        if complete and start == 1 and end is None and content == text:
            self.fully_observed_files[canonical] = snapshot.sha256
        else:
            self.fully_observed_files.pop(canonical, None)
        return {
            "ok": True,
            "action": "read",
            "path": relative,
            "content": content,
        }

    @staticmethod
    def _grep_skip_reason(error: AgentError) -> str:
        message = str(error)
        if "exceeds grep file limit" in message:
            return "file_too_large"
        if "binary file rejected" in message or "could not read UTF-8" in message:
            return "binary_or_non_utf8"
        return "unreadable"

    @staticmethod
    def _grep_result(
        matches: list[str],
        files_scanned: int,
        files_skipped: int,
        *,
        truncated: bool,
        truncation_reason: str | None = None,
        skipped_reasons: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "ok": True,
            "action": "grep",
            "matches": matches,
            "files_scanned": files_scanned,
            "files_skipped": files_skipped,
            "truncated": truncated,
            "truncation_reason": truncation_reason,
        }
        if skipped_reasons:
            result["skipped_reasons"] = {
                key: skipped_reasons[key] for key in sorted(skipped_reasons)
            }
        return result

    def _iter_grep_directory(self, directory: Path) -> Iterable[Path]:
        try:
            children = sorted(directory.iterdir(), key=lambda item: item.name)
        except OSError as exc:
            raise AgentError(f"grep directory could not be scanned: {directory}") from exc
        for candidate in children:
            try:
                if candidate.is_symlink():
                    yield candidate
                    continue
                if candidate.is_dir():
                    yield from self._iter_grep_directory(candidate)
                elif candidate.is_file():
                    yield candidate
            except OSError as exc:
                raise AgentError(
                    f"grep directory entry could not be inspected: {candidate}"
                ) from exc

    def _grep_candidates(
        self, requested_paths: list[str]
    ) -> tuple[list[tuple[str, Path]], bool, dict[str, int]]:
        files: list[tuple[str, Path]] = []
        seen: set[Path] = set()
        skipped_reasons: dict[str, int] = {}
        discovered = 0
        file_limit_hit = False

        def skip(reason: str) -> None:
            skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1

        for requested in requested_paths:
            relative, base = self._resolve(requested, readable=True, must_exist=True)
            if base.is_file():
                candidates: Iterable[Path] = (base,)
            elif base.is_dir():
                candidates = self._iter_grep_directory(base)
            else:
                raise AgentError(f"grep path is not a file or directory: {relative}")

            for candidate in candidates:
                discovered += 1
                if discovered > MAX_GREP_FILES:
                    file_limit_hit = True
                    break
                try:
                    resolved = candidate.resolve(strict=True)
                except (FileNotFoundError, RuntimeError):
                    skip("invalid_symlink")
                    continue
                if not _within(self.root, resolved):
                    raise AgentError(f"grep encountered symlink escape: {candidate}")
                normalized = _canonical_relative(
                    self.root,
                    resolved,
                    original=str(candidate),
                    reject_forbidden=False,
                )
                if not self._scope_allows(normalized, self.readable_scopes):
                    skip("out_of_scope")
                    continue
                if _is_forbidden_path(normalized):
                    skip("forbidden")
                    continue
                if resolved in seen:
                    skip("duplicate")
                    continue
                seen.add(resolved)
                files.append((normalized, resolved))
            if file_limit_hit:
                break
        return files, file_limit_hit, skipped_reasons

    def _grep_action(self, action: dict[str, Any]) -> dict[str, Any]:
        query = action.get("query")
        if not isinstance(query, str) or not query:
            raise AgentError("grep query must be a non-empty string")
        requested_paths = action.get(
            "paths", [scope[0] for scope in self.readable_scopes]
        )
        if not isinstance(requested_paths, list) or any(
            not isinstance(value, str) for value in requested_paths
        ):
            raise AgentError("grep paths must be an array of strings")
        requested_paths = sorted(requested_paths)

        files, file_limit_hit, skipped_reasons = self._grep_candidates(requested_paths)
        matches: list[str] = []
        total_chars = 0
        total_bytes = 0
        total_file_bytes = 0
        files_scanned = 0
        byte_limit_hit = False
        for relative, path in files:
            try:
                file_size = path.stat().st_size
            except OSError:
                skipped_reasons["unreadable"] = skipped_reasons.get("unreadable", 0) + 1
                continue
            if file_size > MAX_GREP_FILE_BYTES:
                skipped_reasons["file_too_large"] = (
                    skipped_reasons.get("file_too_large", 0) + 1
                )
                continue
            if total_file_bytes + file_size > MAX_GREP_TOTAL_BYTES:
                skipped_reasons["total_byte_limit"] = (
                    skipped_reasons.get("total_byte_limit", 0) + 1
                )
                byte_limit_hit = True
                break
            try:
                snapshot = self._read_file(
                    relative,
                    path,
                    max_bytes=MAX_GREP_FILE_BYTES,
                    limit_label="grep file",
                )
            except AgentError as exc:
                reason = self._grep_skip_reason(exc)
                skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1
                continue
            files_scanned += 1
            total_file_bytes += len(snapshot.data)
            for line_number, line in enumerate(snapshot.text.splitlines(), 1):
                if query not in line:
                    continue
                entry = f"{relative}:{line_number}:{line}"
                entry_chars = len(entry) + 1
                entry_bytes = len(entry.encode("utf-8")) + 1
                if (
                    total_chars + entry_chars > MAX_GREP_RESPONSE_CHARS
                    or total_bytes + entry_bytes > MAX_GREP_RESPONSE_BYTES
                ):
                    return self._grep_result(
                        matches,
                        files_scanned,
                        sum(skipped_reasons.values()),
                        truncated=True,
                        truncation_reason="response_limit",
                        skipped_reasons=skipped_reasons,
                    )
                matches.append(entry)
                total_chars += entry_chars
                total_bytes += entry_bytes
                if len(matches) >= MAX_GREP_MATCHES:
                    return self._grep_result(
                        matches,
                        files_scanned,
                        sum(skipped_reasons.values()),
                        truncated=True,
                        truncation_reason="match_limit",
                        skipped_reasons=skipped_reasons,
                    )
        if file_limit_hit:
            skipped_reasons["file_limit"] = skipped_reasons.get("file_limit", 0) + 1
        incomplete = bool(skipped_reasons) or byte_limit_hit
        truncation_reason = (
            "file_limit"
            if file_limit_hit
            else (
                "byte_limit"
                if byte_limit_hit
                else ("file_skip" if incomplete else None)
            )
        )
        return self._grep_result(
            matches,
            files_scanned,
            sum(skipped_reasons.values()),
            truncated=incomplete,
            truncation_reason=truncation_reason,
            skipped_reasons=skipped_reasons,
        )

    def _replace_action(self, action: dict[str, Any]) -> dict[str, Any]:
        old = action.get("old")
        new = action.get("new")
        if not isinstance(old, str) or not old:
            raise AgentError("replace old must be a non-empty string")
        if not isinstance(new, str):
            raise AgentError("replace new must be a string")
        relative, path = self._resolve(
            action.get("path"), writable=True, must_exist=True
        )
        text = self._read_text(relative, path)
        matches = text.count(old)
        count = action.get("count")
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, int) or count < 1
        ):
            raise AgentError("replace count must be a positive integer")
        if matches == 0:
            raise AgentError(f"replace text was not found: {relative}")
        if count is None and matches != 1:
            raise AgentError(
                f"replace text must match exactly once; found {matches}: {relative}"
            )
        if count is not None and count > matches:
            raise AgentError(
                f"replace count {count} exceeds matches {matches}: {relative}"
            )
        replacement_count = 1 if count is None else count
        updated = text.replace(old, new, replacement_count)
        self._atomic_write(relative, path, updated)
        return {
            "ok": True,
            "action": "replace",
            "path": relative,
            "matches": matches,
            "replaced": replacement_count,
        }

    def _write_action(self, action: dict[str, Any]) -> dict[str, Any]:
        content = action.get("content")
        if not isinstance(content, str):
            raise AgentError("write content must be a string")
        relative, path = self._resolve(action.get("path"), writable=True)
        canonical = self._canonical_identity(path)
        exists = path.exists()
        if exists and not path.is_file():
            raise AgentError(f"path is not a regular file: {relative}")
        if exists:
            observed_sha256 = self.fully_observed_files.get(canonical)
            if observed_sha256 is not None:
                current_sha256 = self._current_sha256(relative, path)
                if current_sha256 != observed_sha256:
                    raise AgentError(f"file changed since it was read: {relative}")
            elif path.stat().st_size > 0:
                raise AgentError(f"read existing file before rewriting: {relative}")
        self._atomic_write(relative, path, content)
        return {
            "ok": True,
            "action": "write",
            "path": relative,
            "bytes": len(content.encode("utf-8")),
        }

    def _initial_command_scope_paths(
        self, scopes: tuple[tuple[str, bool], ...]
    ) -> tuple[CommandPathScope, ...]:
        command_scopes: list[CommandPathScope] = []
        seen: set[tuple[Path, bool]] = set()
        for relative, is_directory in scopes:
            try:
                resolved = (self.root / relative).resolve(strict=False)
            except (OSError, RuntimeError) as exc:
                raise AgentError("command scope could not be resolved") from exc
            if not _within(self.root, resolved):
                raise AgentError("command scope escapes sandbox")
            scope = CommandPathScope(resolved, is_directory)
            key = (scope.path, scope.is_directory)
            if key not in seen:
                seen.add(key)
                command_scopes.append(scope)
        return tuple(command_scopes)

    @staticmethod
    def _command_scope_paths(
        scopes: tuple[CommandPathScope, ...]
    ) -> tuple[CommandPathScope, ...]:
        for scope in scopes:
            try:
                current = scope.path.resolve(strict=False)
            except (OSError, RuntimeError) as exc:
                raise AgentError("command scope could not be resolved") from exc
            if current != scope.path:
                raise AgentError("command scope changed since authorization")
        return scopes

    def _command_access_policy(
        self, scratch_path: Path, *, validation: bool
    ) -> CommandAccessPolicy:
        return CommandAccessPolicy(
            readable_paths=(
                self._command_scope_paths(
                    self.validation_read_scopes
                    if self.validation_read_scopes
                    else self._readable_command_scopes
                )
                if validation
                else self._command_scope_paths(self._readable_command_scopes)
            ),
            writable_paths=(
                self._command_scope_paths(self.validation_output_scopes)
                if validation
                else self._command_scope_paths(self._writable_command_scopes)
            ),
            scratch_path=scratch_path,
            validation=validation,
            loopback_ports=self._validation_loopback_ports if validation else (),
            loopback=validation and self._validation_loopback,
            loopback_deny_ports=self._validation_loopback_deny_ports if validation else (),
        )

    @staticmethod
    def _command_rollback_directory_flags() -> int:
        no_follow = getattr(os, "O_NOFOLLOW", 0)
        directory = getattr(os, "O_DIRECTORY", 0)
        if not no_follow or not directory:
            raise AgentError("safe command rollback is unavailable on this platform")
        required_dir_fd = (
            os.open,
            os.stat,
            os.readlink,
            os.unlink,
            os.rmdir,
            os.mkdir,
            os.rename,
            os.symlink,
        )
        if any(function not in os.supports_dir_fd for function in required_dir_fd):
            raise AgentError("safe command rollback is unavailable on this platform")
        if os.listdir not in os.supports_fd or not hasattr(os, "fchmod"):
            raise AgentError("safe command rollback is unavailable on this platform")
        return (
            os.O_RDONLY
            | directory
            | no_follow
            | getattr(os, "O_CLOEXEC", 0)
        )

    def _open_command_root_fd(self) -> int:
        """Open the sandbox root without following any path component."""
        directory_flags = self._command_rollback_directory_flags()
        root_fd: int | None = None
        try:
            root_fd = os.open(os.path.sep, directory_flags)
            for component in self.root.parts[1:]:
                child_fd = os.open(component, directory_flags, dir_fd=root_fd)
                os.close(root_fd)
                root_fd = child_fd
            return root_fd
        except OSError as exc:
            if root_fd is not None:
                os.close(root_fd)
            raise AgentError(
                "command mutation snapshot could not safely open sandbox root"
            ) from exc

    def _open_command_directory_fd(
        self,
        root_fd: int,
        components: tuple[str, ...],
        *,
        missing_ok: bool = False,
    ) -> int | None:
        """Walk a relative path using directory handles and no-follow opens."""
        directory_flags = self._command_rollback_directory_flags()
        current_fd = os.dup(root_fd)
        for component in components:
            try:
                child_fd = os.open(component, directory_flags, dir_fd=current_fd)
            except OSError as exc:
                os.close(current_fd)
                if missing_ok and exc.errno in {
                    errno.ENOENT,
                    errno.ENOTDIR,
                    errno.ELOOP,
                }:
                    return None
                raise AgentError(
                    "command rollback encountered an unsafe directory path"
                ) from exc
            os.close(current_fd)
            current_fd = child_fd
        return current_fd

    @staticmethod
    def _command_entry_stat(parent_fd: int, name: str) -> os.stat_result | None:
        try:
            return os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise AgentError("command mutation snapshot could not inspect path") from exc

    @staticmethod
    def _same_command_inode(first: os.stat_result, second: os.stat_result) -> bool:
        return first.st_dev == second.st_dev and first.st_ino == second.st_ino

    @classmethod
    def _same_command_snapshot_stat(
        cls, first: os.stat_result, second: os.stat_result
    ) -> bool:
        return cls._same_command_inode(first, second) and (
            first.st_mode == second.st_mode
            and first.st_size == second.st_size
            and first.st_mtime_ns == second.st_mtime_ns
            and first.st_ctime_ns == second.st_ctime_ns
        )

    def _open_verified_command_directory(
        self, parent_fd: int, name: str, observed: os.stat_result
    ) -> int:
        directory_flags = self._command_rollback_directory_flags()
        try:
            directory_fd = os.open(name, directory_flags, dir_fd=parent_fd)
            opened = os.fstat(directory_fd)
            if not stat.S_ISDIR(opened.st_mode) or not self._same_command_inode(
                observed, opened
            ):
                os.close(directory_fd)
                raise AgentError("command directory changed during safe inspection")
            return directory_fd
        except OSError as exc:
            raise AgentError(
                "command directory changed during safe inspection"
            ) from exc

    def _snapshot_writable_state(
        self, root_fd: int
    ) -> dict[str, _CommandPathSnapshot]:
        snapshots: dict[str, _CommandPathSnapshot] = {}
        tracked_bytes = 0
        file_open_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )

        def record(
            relative: str,
            parent_fd: int,
            name: str,
            *,
            recurse: bool,
        ) -> None:
            nonlocal tracked_bytes
            if relative in snapshots:
                return
            if len(snapshots) >= MAX_COMMAND_TRACKED_FILES:
                raise AgentError("command mutation snapshot exceeds file limit")
            observed = self._command_entry_stat(parent_fd, name)
            if observed is None:
                snapshots[relative] = _CommandPathSnapshot("missing")
                return

            mode = stat.S_IFMT(observed.st_mode)
            permissions = stat.S_IMODE(observed.st_mode)
            if stat.S_ISREG(mode):
                remaining_bytes = MAX_COMMAND_TRACKED_BYTES - tracked_bytes
                if observed.st_size > remaining_bytes:
                    raise AgentError("command mutation snapshot exceeds byte limit")
                try:
                    file_fd = os.open(name, file_open_flags, dir_fd=parent_fd)
                except OSError as exc:
                    raise AgentError(
                        "command mutation snapshot could not safely read file"
                    ) from exc
                try:
                    opened = os.fstat(file_fd)
                    if (
                        not stat.S_ISREG(opened.st_mode)
                        or not self._same_command_snapshot_stat(observed, opened)
                    ):
                        raise AgentError(
                            "command file changed during safe snapshot"
                        )
                    chunks: list[bytes] = []
                    total = 0
                    while True:
                        chunk = os.read(file_fd, min(65_536, remaining_bytes - total + 1))
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > remaining_bytes:
                            raise AgentError(
                                "command mutation snapshot exceeds byte limit"
                            )
                        chunks.append(chunk)
                    after_read = os.fstat(file_fd)
                    current = self._command_entry_stat(parent_fd, name)
                    if (
                        current is None
                        or not self._same_command_snapshot_stat(opened, after_read)
                        or not self._same_command_snapshot_stat(opened, current)
                    ):
                        raise AgentError("command file changed during safe snapshot")
                    data = b"".join(chunks)
                finally:
                    os.close(file_fd)
                tracked_bytes += len(data)
                snapshots[relative] = _CommandPathSnapshot(
                    f"file:{permissions:o}",
                    hashlib.sha256(data).hexdigest(),
                    content=data,
                )
                return

            if stat.S_ISLNK(mode):
                try:
                    target = os.readlink(name, dir_fd=parent_fd)
                except OSError as exc:
                    raise AgentError(
                        "command mutation snapshot could not inspect symlink"
                    ) from exc
                current = self._command_entry_stat(parent_fd, name)
                if (
                    current is None
                    or not self._same_command_snapshot_stat(observed, current)
                ):
                    raise AgentError("command symlink changed during safe snapshot")
                snapshots[relative] = _CommandPathSnapshot(
                    "symlink",
                    hashlib.sha256(os.fsencode(target)).hexdigest(),
                    symlink_target=target,
                )
                return

            if stat.S_ISDIR(mode):
                snapshots[relative] = _CommandPathSnapshot(
                    f"directory:{permissions:o}"
                )
                if not recurse:
                    return
                directory_fd = self._open_verified_command_directory(
                    parent_fd, name, observed
                )
                try:
                    try:
                        children = sorted(os.listdir(directory_fd))
                    except OSError as exc:
                        raise AgentError(
                            "command mutation snapshot could not scan directory"
                        ) from exc
                    for child in children:
                        record(
                            f"{relative}/{child}",
                            directory_fd,
                            child,
                            recurse=True,
                        )
                    after_scan = os.fstat(directory_fd)
                    current = self._command_entry_stat(parent_fd, name)
                    if (
                        current is None
                        or not self._same_command_snapshot_stat(observed, after_scan)
                        or not self._same_command_snapshot_stat(observed, current)
                    ):
                        raise AgentError("command directory changed during safe snapshot")
                finally:
                    os.close(directory_fd)
                return

            snapshots[relative] = _CommandPathSnapshot(f"special:{mode:o}")

        for relative, is_directory in sorted(self.writable_scopes):
            parts = Path(relative).parts
            parent_fd = self._open_command_directory_fd(root_fd, parts[:-1])
            if parent_fd is None:
                raise AgentError("command mutation snapshot could not open scope parent")
            try:
                record(relative, parent_fd, parts[-1], recurse=is_directory)
            finally:
                os.close(parent_fd)
        return snapshots

    def _record_command_mutations(
        self,
        before: dict[str, _CommandPathSnapshot],
        after: dict[str, _CommandPathSnapshot],
    ) -> list[str]:
        changed = {
            relative
            for relative in set(before) | set(after)
            if before.get(relative) != after.get(relative)
        }
        if changed:
            self._invalidate_all_observations()
            self.changed_paths.update(changed)
            self.mutation_generation += 1
        return sorted(changed)

    def _remove_command_entry(self, parent_fd: int, name: str) -> None:
        observed = self._command_entry_stat(parent_fd, name)
        if observed is None:
            return
        if stat.S_ISDIR(observed.st_mode):
            directory_fd = self._open_verified_command_directory(
                parent_fd, name, observed
            )
            try:
                opened = os.fstat(directory_fd)
                os.fchmod(
                    directory_fd,
                    stat.S_IMODE(opened.st_mode) | stat.S_IRWXU,
                )
                try:
                    children = sorted(os.listdir(directory_fd))
                except OSError as exc:
                    raise AgentError(
                        "command rollback could not safely scan directory"
                    ) from exc
                for child in children:
                    self._remove_command_entry(directory_fd, child)
                current = self._command_entry_stat(parent_fd, name)
                if current is None or not self._same_command_inode(observed, current):
                    raise AgentError("command directory changed during rollback")
                os.rmdir(name, dir_fd=parent_fd)
            except OSError as exc:
                raise AgentError("command rollback could not safely remove directory") from exc
            finally:
                os.close(directory_fd)
            return

        current = self._command_entry_stat(parent_fd, name)
        if current is None:
            return
        if not self._same_command_inode(observed, current):
            raise AgentError("command entry changed during rollback")
        try:
            os.unlink(name, dir_fd=parent_fd)
        except OSError as exc:
            raise AgentError("command rollback could not safely remove entry") from exc

    def _ensure_command_directory(
        self, parent_fd: int, name: str, permissions: int
    ) -> None:
        observed = self._command_entry_stat(parent_fd, name)
        if observed is not None and not stat.S_ISDIR(observed.st_mode):
            self._remove_command_entry(parent_fd, name)
            observed = None
        if observed is None:
            try:
                os.mkdir(name, permissions | stat.S_IRWXU, dir_fd=parent_fd)
            except OSError as exc:
                raise AgentError("command rollback could not safely create directory") from exc
            observed = self._command_entry_stat(parent_fd, name)
            if observed is None:
                raise AgentError("command rollback could not verify directory creation")
        directory_fd = self._open_verified_command_directory(
            parent_fd, name, observed
        )
        try:
            os.fchmod(directory_fd, permissions | stat.S_IRWXU)
        except OSError as exc:
            raise AgentError("command rollback could not safely prepare directory") from exc
        finally:
            os.close(directory_fd)

    def _restore_command_file(
        self, parent_fd: int, name: str, snapshot: _CommandPathSnapshot
    ) -> None:
        if snapshot.content is None:
            raise AgentError("checkpoint is missing file contents")
        permissions = int(snapshot.kind.split(":", 1)[1], 8)
        temporary_name: str | None = None
        temporary_fd: int | None = None
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            for _attempt in range(32):
                candidate = f".qwen-rollback-{secrets.token_hex(12)}"
                try:
                    temporary_fd = os.open(
                        candidate, flags, 0o600, dir_fd=parent_fd
                    )
                    temporary_name = candidate
                    break
                except FileExistsError:
                    continue
            if temporary_fd is None or temporary_name is None:
                raise AgentError("command rollback could not allocate temporary file")
            remaining = memoryview(snapshot.content)
            while remaining:
                written = os.write(temporary_fd, remaining)
                if written <= 0:
                    raise OSError(errno.EIO, "short rollback file write")
                remaining = remaining[written:]
            os.fchmod(temporary_fd, permissions)
            os.fsync(temporary_fd)
            os.close(temporary_fd)
            temporary_fd = None

            existing = self._command_entry_stat(parent_fd, name)
            if existing is not None and stat.S_ISDIR(existing.st_mode):
                self._remove_command_entry(parent_fd, name)
            os.rename(
                temporary_name,
                name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
            )
            temporary_name = None
        except AgentError:
            raise
        except OSError as exc:
            raise AgentError("command rollback could not safely restore file") from exc
        finally:
            if temporary_fd is not None:
                os.close(temporary_fd)
            if temporary_name is not None:
                try:
                    os.unlink(temporary_name, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise AgentError(
                        "command rollback could not remove temporary file"
                    ) from exc

    def _restore_command_symlink(
        self, parent_fd: int, name: str, snapshot: _CommandPathSnapshot
    ) -> None:
        if snapshot.symlink_target is None:
            raise AgentError("checkpoint is missing symlink target")
        temporary_name: str | None = None
        try:
            for _attempt in range(32):
                candidate = f".qwen-rollback-{secrets.token_hex(12)}"
                try:
                    os.symlink(snapshot.symlink_target, candidate, dir_fd=parent_fd)
                    temporary_name = candidate
                    break
                except FileExistsError:
                    continue
            if temporary_name is None:
                raise AgentError("command rollback could not allocate temporary symlink")
            existing = self._command_entry_stat(parent_fd, name)
            if existing is not None and stat.S_ISDIR(existing.st_mode):
                self._remove_command_entry(parent_fd, name)
            os.rename(
                temporary_name,
                name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
            )
            temporary_name = None
        except AgentError:
            raise
        except OSError as exc:
            raise AgentError("command rollback could not safely restore symlink") from exc
        finally:
            if temporary_name is not None:
                try:
                    os.unlink(temporary_name, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise AgentError(
                        "command rollback could not remove temporary symlink"
                    ) from exc

    def _set_command_directory_mode(
        self, root_fd: int, relative: str, permissions: int
    ) -> None:
        parts = Path(relative).parts
        parent_fd = self._open_command_directory_fd(root_fd, parts[:-1])
        if parent_fd is None:
            raise AgentError("command rollback could not reopen directory parent")
        try:
            observed = self._command_entry_stat(parent_fd, parts[-1])
            if observed is None or not stat.S_ISDIR(observed.st_mode):
                raise AgentError("command rollback directory changed unexpectedly")
            directory_fd = self._open_verified_command_directory(
                parent_fd, parts[-1], observed
            )
            try:
                os.fchmod(directory_fd, permissions)
            finally:
                os.close(directory_fd)
        finally:
            os.close(parent_fd)

    def _restore_writable_state(
        self,
        before: dict[str, _CommandPathSnapshot],
        after: dict[str, _CommandPathSnapshot],
        root_fd: int,
    ) -> list[str]:
        """Restore command changes using only anchored, no-follow operations."""
        changed = sorted(
            (
                relative
                for relative in set(before) | set(after)
                if before.get(relative) != after.get(relative)
            ),
            key=lambda relative: (len(Path(relative).parts), relative),
        )
        changed_set = set(changed)
        work: list[str] = []
        for relative in changed:
            parts = Path(relative).parts
            covered_by_replaced_parent = any(
                "/".join(parts[:index]) in changed_set
                and (
                    before.get("/".join(parts[:index])) is None
                    or before["/".join(parts[:index])].kind == "missing"
                    or not before["/".join(parts[:index])].kind.startswith(
                        "directory:"
                    )
                )
                for index in range(1, len(parts))
            )
            if not covered_by_replaced_parent:
                work.append(relative)

        directories_to_prepare: set[str] = set()
        for relative in changed:
            parts = Path(relative).parts
            for index in range(1, len(parts)):
                ancestor = "/".join(parts[:index])
                ancestor_snapshot = before.get(ancestor)
                if (
                    ancestor_snapshot is not None
                    and ancestor_snapshot.kind.startswith("directory:")
                ):
                    directories_to_prepare.add(ancestor)
            snapshot = before.get(relative)
            if snapshot is not None and snapshot.kind.startswith("directory:"):
                directories_to_prepare.add(relative)

        directory_modes: list[tuple[str, int]] = []
        try:
            try:
                # Prepare every tracked directory needed by a changed path.
                # This also handles a command that temporarily removed parent
                # write permission before failing.
                for relative in sorted(
                    directories_to_prepare,
                    key=lambda item: (len(Path(item).parts), item),
                ):
                    snapshot = before[relative]
                    permissions = int(snapshot.kind.split(":", 1)[1], 8)
                    directory_modes.append((relative, permissions))
                    parts = Path(relative).parts
                    parent_fd = self._open_command_directory_fd(root_fd, parts[:-1])
                    if parent_fd is None:
                        raise AgentError(
                            "command rollback could not open directory parent"
                        )
                    try:
                        self._ensure_command_directory(
                            parent_fd, parts[-1], permissions
                        )
                    finally:
                        os.close(parent_fd)

                # Real parent directories now exist before their children are
                # restored, so no operation can traverse a replaced symlink.
                for relative in work:
                    snapshot = before.get(relative)
                    if snapshot is not None and snapshot.kind.startswith("directory:"):
                        continue
                    parts = Path(relative).parts
                    parent_fd = self._open_command_directory_fd(root_fd, parts[:-1])
                    if parent_fd is None:
                        raise AgentError("command rollback could not open path parent")
                    try:
                        if snapshot is None or snapshot.kind == "missing":
                            self._remove_command_entry(parent_fd, parts[-1])
                        elif snapshot.kind.startswith("file:"):
                            self._restore_command_file(parent_fd, parts[-1], snapshot)
                        elif snapshot.kind == "symlink":
                            self._restore_command_symlink(parent_fd, parts[-1], snapshot)
                        else:
                            raise AgentError(
                                "checkpoint contains an unsupported file type"
                            )
                    finally:
                        os.close(parent_fd)
            finally:
                # Always put tracked directory permissions back, even if a
                # later restore step fails and the caller must fail closed.
                for relative, permissions in reversed(directory_modes):
                    self._set_command_directory_mode(
                        root_fd, relative, permissions
                    )
        except AgentError as exc:
            raise AgentError("failed command changes could not be rolled back") from exc
        except (OSError, ValueError) as exc:
            raise AgentError("failed command changes could not be rolled back") from exc
        return changed

    def _run_command_argv(
        self, argv: tuple[str, ...], *, validation: bool
    ) -> dict[str, Any]:
        executable = _resolve_command_executable(argv[0], self.root)
        sandbox = _discover_command_sandbox()
        root_fd: int | None = None
        before: dict[str, _CommandPathSnapshot] | None = None
        completed: CommandResult | None = None
        rolled_back_paths: list[str] = []
        command_changed_paths: list[str] = []
        try:
            if not validation:
                root_fd = self._open_command_root_fd()
                before = self._snapshot_writable_state(root_fd)
            try:
                with tempfile.TemporaryDirectory(prefix="qwen-command-") as directory:
                    scratch_path = Path(directory).resolve(strict=True)
                    access_policy = self._command_access_policy(
                        scratch_path, validation=validation
                    )
                    completed = sandbox.run(
                        (str(executable), *argv[1:]),
                        sandbox_root=self.root,
                        access_policy=access_policy,
                        environment=_safe_environment(scratch_path),
                        timeout=COMMAND_TIMEOUT_SECONDS,
                    )
                    if completed.returncode == 0 and _flutter_cache_access_denied(
                        executable,
                        self.root,
                        completed.stdout + "\n" + completed.stderr,
                    ):
                        completed = CommandResult(
                            1,
                            completed.stdout,
                            completed.stderr
                            + "\nFlutter SDK cache access was denied by the command sandbox.",
                        )
            finally:
                if before is not None and root_fd is not None:
                    try:
                        after = self._snapshot_writable_state(root_fd)
                        if completed is None or completed.returncode != 0:
                            rolled_back_paths = self._restore_writable_state(
                                before, after, root_fd
                            )
                            after = self._snapshot_writable_state(root_fd)
                            if after != before:
                                raise AgentError(
                                    "failed command changes could not be rolled back completely"
                                )
                            self.rollback_count += len(rolled_back_paths)
                        command_changed_paths = self._record_command_mutations(
                            before, after
                        )
                    except AgentError as exc:
                        # A post-command tracking failure must invalidate validation
                        # state instead of allowing an unobserved project mutation.
                        self._invalidate_all_observations()
                        self.mutation_generation += 1
                        raise AgentError(
                            "failed command changes could not be safely tracked or rolled back"
                        ) from exc
        finally:
            if root_fd is not None:
                os.close(root_fd)
        if completed is None:
            raise AgentError("command did not return a result")
        result = {
            "ok": completed.returncode == 0,
            "action": "run",
            "command": " ".join(argv),
            "returncode": completed.returncode,
            "stdout": _redact_command_scratch(
                completed.stdout, scratch_path
            )[-MAX_COMMAND_OUTPUT_CHARS:],
            "stderr": _redact_command_scratch(
                completed.stderr, scratch_path
            )[-MAX_COMMAND_OUTPUT_CHARS:],
        }
        if rolled_back_paths:
            result["rolled_back_paths"] = rolled_back_paths
        if command_changed_paths:
            result["changed_paths"] = command_changed_paths
        return result

    def _run_action(self, action: dict[str, Any]) -> dict[str, Any]:
        command = action.get("command")
        argv = _parse_command(command)
        if not _command_allowed(argv, self.allowed_commands):
            raise AgentError(f"command is not allowlisted: {command}")
        return self._run_command_argv(argv, validation=False)

    def run_validation_command(self, argv: tuple[str, ...]) -> dict[str, Any]:
        # Only the host's ValidationRunner calls this path with parsed policy argv.
        return self._run_command_argv(argv, validation=True)

    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(action, dict):
            raise AgentError("action must be a JSON object")
        name = action.get("action")
        if name == "read":
            return self._read_action(action)
        if name == "grep":
            return self._grep_action(action)
        if name == "replace":
            return self._replace_action(action)
        if name == "write":
            return self._write_action(action)
        if name == "run":
            return self._run_action(action)
        if name == "done":
            summary = action.get("summary")
            if not isinstance(summary, str) or not summary.strip():
                raise AgentError("done summary must be a non-empty string")
            if len(summary) > 500 or summary.count("\n") > 4:
                raise AgentError("done summary is too long")
            return {"ok": True, "action": "done", "summary": summary.strip()}
        raise AgentError(f"unknown action: {name!r}")


class ValidationRunner:
    """Run required host validation through SandboxAgent's command backend."""

    def __init__(self, agent: SandboxAgent, policy: ValidationPolicy) -> None:
        self.agent = agent
        self.policy = policy

    def run(
        self,
        *,
        on_result: Callable[[int, ValidationResult], None] | None = None,
    ) -> tuple[ValidationResult, ...]:
        results: list[ValidationResult] = []
        for index, argv in enumerate(self.policy.commands, 1):
            command = shlex.join(argv)
            try:
                raw = self.agent.run_validation_command(argv)
                returncode = raw.get("returncode")
                if isinstance(returncode, bool) or not isinstance(returncode, int):
                    returncode = 1
                result = ValidationResult(
                    command,
                    returncode,
                    raw.get("stdout", ""),
                    raw.get("stderr", ""),
                )
            except AgentError as exc:
                result = ValidationResult(
                    command,
                    127,
                    "",
                    _truncate_context(
                        f"validation command execution failed: {exc}",
                        MAX_COMMAND_OUTPUT_CHARS,
                    ),
                )
            results.append(result)
            if on_result is not None:
                on_result(index, result)
            if not result.passed:
                break
        return tuple(results)


def _parse_command(command: Any) -> tuple[str, ...]:
    if not isinstance(command, str) or not command.strip() or "\x00" in command:
        raise AgentError("command must be a non-empty string")
    try:
        validate_text(
            command,
            field="command",
            max_bytes=MAX_COMMAND_BYTES,
            max_chars=MAX_COMMAND_CHARS,
            code="COMMAND_TOO_LONG",
        )
    except InputLimitError as exc:
        raise AgentError(str(exc)) from exc
    if any(symbol in command for symbol in (";", "|", "&", ">", "<", "$", chr(96))):
        raise AgentError("shell operators are not allowed")
    try:
        argv = tuple(shlex.split(command))
    except ValueError as exc:
        raise AgentError("command has invalid shell quoting") from exc
    if not argv:
        raise AgentError("command must not be empty")
    executable = Path(argv[0]).name.lower()
    if executable in FORBIDDEN_COMMANDS:
        raise AgentError(f"network command is forbidden: {executable}")
    if executable == "git" and len(argv) > 1 and argv[1] in FORBIDDEN_GIT_COMMANDS:
        raise AgentError(f"git {argv[1]} is forbidden")
    if executable in {"npm", "pnpm", "yarn", "pip", "pip3"} and len(argv) > 1:
        if argv[1] in FORBIDDEN_INSTALL_COMMANDS:
            raise AgentError(f"package command is forbidden: {executable} {argv[1]}")
    return argv


def _command_allowed(
    argv: tuple[str, ...], allowed_commands: tuple[tuple[str, ...], ...]
) -> bool:
    return argv in allowed_commands


class ValidationPhase(str, Enum):
    EDITING = "EDITING"
    MODEL_DONE = "MODEL_DONE"
    VALIDATING = "VALIDATING"
    VALIDATED = "VALIDATED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class ValidationResult:
    command: str
    returncode: int
    stdout: str
    stderr: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "stdout",
            _truncate_context(self.stdout if isinstance(self.stdout, str) else "", MAX_COMMAND_OUTPUT_CHARS),
        )
        object.__setattr__(
            self,
            "stderr",
            _truncate_context(self.stderr if isinstance(self.stderr, str) else "", MAX_COMMAND_OUTPUT_CHARS),
        )

    @property
    def passed(self) -> bool:
        return self.returncode == 0

    @property
    def failure_kind(self) -> str:
        if self.passed:
            return "passed"
        output = f"{self.stderr}\n{self.stdout}".casefold()
        launch_failure_markers = (
            "bad interpreter",
            "command not found",
            "exec format error",
            "validation command execution failed:",
            "sandbox-exec:",
        )
        if any(marker in output for marker in launch_failure_markers) or re.search(
            r"error opening .+:\s*operation not permitted", output
        ):
            return "infrastructure_error"
        has_test_failure_summary = re.search(
            r"\b(?:fail|failed|assertion|test suites?|tests? failed)\b",
            output,
        ) is not None
        if self.returncode in {126, 127} and not has_test_failure_summary:
            return "infrastructure_error"
        return "test_failure"

    def feedback(self, validation_round: int) -> dict[str, Any]:
        return {
            "ok": False,
            "action": "validation",
            "command": self.command,
            "returncode": self.returncode,
            "failure_kind": self.failure_kind,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "validation_round": validation_round,
        }


def _validation_result_record(result: ValidationResult, *, cwd: Path) -> dict[str, Any]:
    """Keep bounded status metadata without copying command output into results."""
    return {
        "command": result.command,
        "cwd": str(cwd),
        "returncode": result.returncode,
        "passed": result.passed,
        "failure_kind": result.failure_kind,
    }


@dataclass
class ValidationState:
    phase: ValidationPhase = ValidationPhase.EDITING
    validation_rounds: int = 0
    last_results: tuple[ValidationResult, ...] = ()
    failures_total: int = 0
    mutation_generation: int = 0
    validated_generation: int | None = None
    repair_required: bool = False

    def mark_mutation(self, generation: int) -> None:
        self.mutation_generation = generation
        self.phase = ValidationPhase.EDITING
        self.validated_generation = None
        self.repair_required = False

    def finish_post_edit_check(
        self,
        results: Iterable[ValidationResult],
        generation: int,
    ) -> bool:
        self.last_results = tuple(results)
        self.failures_total += sum(not result.passed for result in self.last_results)
        self.mutation_generation = generation
        if self.last_results and all(result.passed for result in self.last_results):
            self.phase = ValidationPhase.EDITING
            self.validated_generation = None
            self.repair_required = False
            return True
        self.phase = ValidationPhase.FAILED
        self.validated_generation = None
        self.repair_required = True
        return False

    def mark_model_done(self) -> None:
        self.phase = ValidationPhase.MODEL_DONE

    def prepare_retry(self) -> None:
        if self.phase == ValidationPhase.FAILED:
            self.phase = ValidationPhase.EDITING

    def start_round(self, limit: int) -> int:
        if self.validation_rounds >= limit:
            raise RuntimeError(f"AGENT_VALIDATION_LIMIT: {limit}")
        self.validation_rounds += 1
        self.phase = ValidationPhase.VALIDATING
        return self.validation_rounds

    def finish_round(
        self,
        results: Iterable[ValidationResult],
        generation: int,
    ) -> bool:
        self.last_results = tuple(results)
        self.failures_total += sum(not result.passed for result in self.last_results)
        self.mutation_generation = generation
        if self.last_results and all(result.passed for result in self.last_results):
            self.phase = ValidationPhase.VALIDATED
            self.validated_generation = generation
            self.repair_required = False
            return True
        self.phase = ValidationPhase.FAILED
        self.validated_generation = None
        self.repair_required = True
        return False

    @property
    def failure_count(self) -> int:
        return sum(not result.passed for result in self.last_results)


@dataclass(frozen=True)
class ValidationPolicy:
    commands: tuple[tuple[str, ...], ...]

    @classmethod
    def from_commands(
        cls,
        commands: Iterable[str] | None,
    ) -> "ValidationPolicy":
        if commands is None:
            return cls(())
        if isinstance(commands, (str, bytes)):
            raise AgentError("validation_commands must be an array of strings")
        try:
            requested = tuple(commands)
        except TypeError as exc:
            raise AgentError("validation_commands must be an array of strings") from exc
        if len(requested) > MAX_VALIDATION_COMMANDS:
            raise InputLimitError(
                "TOO_MANY_VALIDATION_COMMANDS",
                "validation_commands",
                len(requested),
                MAX_VALIDATION_COMMANDS,
                "count",
            )
        parsed: list[tuple[str, ...]] = []
        for command in requested:
            argv = _parse_command(command)
            executable_name = Path(argv[0]).name.casefold()
            if executable_name in {
                "npm",
                "npx",
                "pnpm",
                "yarn",
                "bun",
                "sh",
                "bash",
                "zsh",
            } or "/node_modules/.bin/" in argv[0].replace("\\", "/"):
                raise AgentError(
                    "host validation must invoke a direct executable with an "
                    "explicit argv; package-manager, shell, and node_modules/.bin "
                    "wrappers are not supported"
                )
            parsed.append(argv)
        return cls(tuple(parsed))

    @property
    def count(self) -> int:
        return len(self.commands)

    @property
    def display_commands(self) -> tuple[str, ...]:
        return tuple(shlex.join(argv) for argv in self.commands)


def _trusted_command_paths() -> tuple[Path, ...]:
    candidates: tuple[Path, ...] = (
        Path(sys.prefix) / "bin",
        Path("/usr/bin"),
        Path("/bin"),
        Path("/usr/sbin"),
        Path("/sbin"),
    )
    if sys.platform == "darwin":
        candidates += (Path("/opt/homebrew/bin"),)
    paths: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except (FileNotFoundError, OSError, RuntimeError):
            continue
        if not resolved.is_dir() or resolved in seen:
            continue
        seen.add(resolved)
        paths.append(resolved)
    return tuple(paths)


def _safe_environment(scratch_path: Path | None = None) -> dict[str, str]:
    environment = {
        "PATH": os.pathsep.join(str(path) for path in _trusted_command_paths()),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    if scratch_path is not None:
        environment.update(
            {
                "HOME": str(scratch_path),
                "TMPDIR": str(scratch_path),
                "PYTHONPYCACHEPREFIX": str(scratch_path / "pycache"),
                "PYTHONNOUSERSITE": "1",
            }
        )
    return environment


def _redact_command_scratch(output: str, scratch_path: Path) -> str:
    return output.replace(str(scratch_path), "[command scratch]")


def _resolve_command_executable(argv0: str, sandbox_root: Path) -> Path:
    if "/" in argv0 or os.sep in argv0:
        candidate = Path(argv0)
        if not candidate.is_absolute():
            candidate = sandbox_root / candidate
    else:
        selected = shutil.which(
            argv0, path=_safe_environment()["PATH"]
        )
        if selected is None:
            raise AgentError("command executable was not found")
        candidate = Path(selected)
    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, OSError, RuntimeError) as exc:
        raise AgentError("command executable was not found") from exc
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise AgentError("command executable is not runnable")
    return resolved


def _tcp_ports(ports: list[int] | tuple[int, ...], field: str) -> tuple[int, ...]:
    if not isinstance(ports, (list, tuple)) or len(ports) > 64 or any(
        type(port) is not int or not 1 <= port <= 65535 for port in ports
    ):
        raise AgentError(f"{field} must contain up to 64 valid TCP ports")
    return tuple(dict.fromkeys(ports))


def validation_tcp_policy(
    loopback: bool,
    ports: list[int] | tuple[int, ...],
    deny_ports: list[int] | tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Resolve a host recipe against the current model endpoint."""
    if not isinstance(loopback, bool):
        raise AgentError("validation_loopback must be a boolean")
    selected = _tcp_ports(ports, "validation_loopback_ports")
    denied = _tcp_ports(deny_ports, "validation_loopback_deny_ports")
    if not loopback and not selected:
        return selected, denied
    endpoint = urlsplit(_configured_base_url())
    endpoint_port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
    if endpoint_port in selected:
        raise AgentError("validation_loopback_ports cannot include the QWEN_BASE_URL port")
    return selected, tuple(dict.fromkeys((*denied, endpoint_port)))


def _sbpl_parameter(name: str) -> str:
    return f'(param "{name}")'


def _sbpl_hash_string(value: str) -> str:
    if any(character in value for character in ('"', "\n", "\r")):
        raise AgentError("SBPL static string contains an unsupported character")
    encoded = json.dumps(value).replace("\\\\", "\\")
    return f"#{encoded}"


def _forbidden_command_path_suffix() -> str:
    return f"([^/]+/)*({forbidden_path_component_regex()})(/.*)?$"


def _forbidden_command_path_regex(sandbox_root: Path) -> str:
    root = str(sandbox_root).rstrip("/") or "/"
    separator = "" if root == "/" else "/"
    # The root is escaped before it becomes a profile regular expression; all
    # filename matching is static rather than derived from caller path input.
    return f"^{re.escape(root)}{separator}{_forbidden_command_path_suffix()}"


def _sbpl_forbidden_command_path_filter(sandbox_root: Path) -> str:
    root = str(sandbox_root).rstrip("/") or "/"
    separator = "" if root == "/" else "/"
    suffix = f"{separator}{_forbidden_command_path_suffix()}"
    # Keep the caller-selected root in a parameter and quote it in SBPL. This
    # handles valid paths containing regex or SBPL-special characters safely.
    return (
        f'(regex (string-append "^" '
        f'(regex-quote {_sbpl_parameter("SANDBOX_ROOT")}) '
        f"{_sbpl_hash_string(suffix)}))"
    )


def _command_scope_predicate(
    parameter: str, scope: CommandPathScope
) -> str:
    operation = "subpath" if scope.is_directory else "literal"
    return f"({operation} {parameter})"


def _approved_developer_directory(path: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=True)
    except (FileNotFoundError, OSError, RuntimeError):
        return None
    if not resolved.is_dir():
        return None

    command_line_tools = Path("/Library/Developer/CommandLineTools")
    try:
        if resolved == command_line_tools.resolve(strict=True):
            return resolved
    except (FileNotFoundError, OSError, RuntimeError):
        pass

    applications = Path("/Applications")
    try:
        relative = resolved.relative_to(applications)
    except ValueError:
        return None
    if (
        len(relative.parts) == 3
        and relative.parts[0].casefold().startswith("xcode")
        and relative.parts[0].casefold().endswith(".app")
        and relative.parts[1:] == ("Contents", "Developer")
    ):
        return resolved
    return None


def _approved_flutter_sdk_paths(
    executable: Path, sandbox_root: Path
) -> tuple[Path, Path] | None:
    """Return a Flutter SDK root and cache dir for host validation only."""
    try:
        resolved = executable.resolve(strict=True)
        if resolved.name.casefold() != "flutter" or resolved.parent.name.casefold() != "bin":
            return None
        sdk_root = resolved.parent.parent.resolve(strict=True)
        cache_path = (resolved.parent / "cache").resolve(strict=True)
    except (FileNotFoundError, OSError, RuntimeError):
        return None
    if (
        not sdk_root.is_dir()
        or not cache_path.is_dir()
        or cache_path == sdk_root
        or not _within(sdk_root, cache_path)
        or _within(sandbox_root, sdk_root)
        or _within(sdk_root, sandbox_root)
    ):
        return None
    return sdk_root, cache_path


def _flutter_cache_access_denied(
    executable: Path, sandbox_root: Path, output: str
) -> bool:
    paths = _approved_flutter_sdk_paths(executable, sandbox_root)
    if paths is None:
        return False
    cache_path = str(paths[1])
    permission_errors = (
        "operation not permitted",
        "permission denied",
        "read-only file system",
    )
    return any(
        cache_path in line
        and any(marker in line.casefold() for marker in permission_errors)
        for line in output.splitlines()
    )


def _active_developer_directory() -> Path | None:
    """Read the host-selected Apple toolchain for validation commands only."""
    if sys.platform != "darwin":
        return None
    executable = Path("/usr/bin/xcode-select")
    if not executable.is_file() or not os.access(executable, os.X_OK):
        return None
    try:
        result = subprocess.run(
            [str(executable), "-p"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_safe_environment(),
            shell=False,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0 or len(result.stdout) > MAX_PATH_BYTES:
        return None
    try:
        output = result.stdout.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if len(output) > MAX_PATH_CHARS:
        return None
    value = output.rstrip("\r\n")
    if not value or "\n" in value or "\r" in value:
        return None
    candidate = Path(value)
    if not candidate.is_absolute():
        return None
    return _approved_developer_directory(candidate)


def _macos_runtime_paths(executable: Path) -> tuple[Path, ...]:
    candidates = [
        Path("/System"),
        Path("/usr/bin"),
        Path("/usr/sbin"),
        Path("/bin"),
        Path("/sbin"),
        Path("/usr/lib"),
        Path("/usr/share"),
        Path("/Library/Apple"),
        Path("/Library/Frameworks"),
        Path("/Library/PrivateFrameworks"),
        Path(sys.prefix),
    ]
    homebrew = Path("/opt/homebrew")
    worker_executable = Path(sys.executable).resolve(strict=False)
    if _within(homebrew, executable) or _within(homebrew, worker_executable):
        candidates.append(homebrew)
    paths: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except (FileNotFoundError, OSError, RuntimeError):
            continue
        if not resolved.is_dir() or resolved in seen:
            continue
        seen.add(resolved)
        paths.append(resolved)
    return tuple(paths)


def _flutter_tool_pubspecs(flutter_root: Path) -> tuple[Path, ...]:
    """Return only Flutter tool dependency metadata within the public pub cache."""
    config = flutter_root / "packages/flutter_tools/.dart_tool/package_config.json"
    try:
        cache = (Path.home() / ".pub-cache/hosted/pub.dev").resolve(strict=True)
        document = json.loads(read_bounded_file(config, 2_000_000, field="Flutter tool config"))
        packages = document["packages"]
        if not isinstance(packages, list) or len(packages) > 256:
            return ()
        paths: set[Path] = set()
        for package in packages:
            if not isinstance(package, dict) or not isinstance(package.get("rootUri"), str):
                continue
            uri = urlsplit(package["rootUri"])
            if uri.scheme != "file" or uri.netloc:
                continue
            root = Path(unquote(uri.path)).resolve(strict=True)
            if not _within(cache, root):
                continue
            pubspec = (root / "pubspec.yaml").resolve(strict=True)
            if _within(cache, pubspec) and pubspec.name == "pubspec.yaml" and pubspec.is_file():
                paths.add(pubspec)
        return tuple(sorted(paths))
    except (OSError, ValueError, KeyError, TypeError):
        return ()


def _macos_sandbox_profile(
    sandbox_root: Path,
    executable: Path,
    access_policy: CommandAccessPolicy,
    *,
    active_developer_directory: Path | None = None,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    developer_directory = None
    if access_policy.validation and active_developer_directory is not None:
        developer_directory = _approved_developer_directory(
            active_developer_directory
        )
        if developer_directory is None:
            raise AgentError("active developer directory is not supported")

    parameters: list[tuple[str, str]] = [
        ("SANDBOX_ROOT", str(sandbox_root)),
        ("EXECUTABLE", str(executable)),
        ("SCRATCH", str(access_policy.scratch_path)),
    ]
    forbidden = _sbpl_forbidden_command_path_filter(sandbox_root)
    rules = [
        "(version 1)",
        "(deny default)",
        # Keep system.sb for runtime bootstrap only; do not import its optional
        # system-network rules so network access remains denied by default.
        '(import "system.sb")',
        "(allow process-fork)",
        "(allow signal (target same-sandbox))",
        f"(allow file-read-metadata file-test-existence (path-ancestors {_sbpl_parameter('SANDBOX_ROOT')}))",
        # Interpreters inspect their current working directory during startup;
        # grant access to the directory object itself, not its children.
        f"(allow file-read-data file-read-metadata (literal {_sbpl_parameter('SANDBOX_ROOT')}))",
        f"(allow file-read* file-map-executable (literal {_sbpl_parameter('EXECUTABLE')}))",
        f"(allow process-exec (literal {_sbpl_parameter('EXECUTABLE')}))",
        f"(allow file-read-metadata file-test-existence (path-ancestors {_sbpl_parameter('EXECUTABLE')}))",
        f"(allow file-read* file-map-executable (subpath {_sbpl_parameter('SCRATCH')}))",
        f"(allow file-write* (subpath {_sbpl_parameter('SCRATCH')}))",
        f"(allow file-read-metadata file-test-existence (path-ancestors {_sbpl_parameter('SCRATCH')}))",
    ]
    if access_policy.validation:
        ports, denied = validation_tcp_policy(
            access_policy.loopback, access_policy.loopback_ports,
            access_policy.loopback_deny_ports,
        )
        allowed = ("*",) if access_policy.loopback else ports
        for action, targets in (("allow", allowed), ("deny", denied)):
            for port in targets:
                rules.extend([
                    f'({action} network-bind (local tcp "localhost:{port}"))',
                    f'({action} network-inbound (local tcp "localhost:{port}"))',
                    f'({action} network-outbound (remote tcp "localhost:{port}"))',
                ])
    for access, scopes in (
        ("READABLE", access_policy.readable_paths),
        ("WRITABLE", access_policy.writable_paths),
    ):
        for index, scope in enumerate(scopes):
            parameter_name = f"{access}_{index}"
            parameters.append((parameter_name, str(scope.path)))
            parameter = _sbpl_parameter(parameter_name)
            predicate = _command_scope_predicate(parameter, scope)
            if access == "READABLE":
                rules.append(
                    f"(allow file-read* file-map-executable {predicate})"
                )
            else:
                rules.append(f"(allow file-write* {predicate})")
            rules.append(
                f"(allow file-read-metadata file-test-existence (path-ancestors {parameter}))"
            )
    runtime_paths = list(_macos_runtime_paths(executable))
    flutter_cache_path = None
    if developer_directory is not None and developer_directory not in runtime_paths:
        runtime_paths.append(developer_directory)
    if access_policy.validation:
        flutter_paths = _approved_flutter_sdk_paths(executable, sandbox_root)
        if flutter_paths is not None:
            flutter_sdk_root, flutter_cache_path = flutter_paths
            if flutter_sdk_root not in runtime_paths:
                runtime_paths.append(flutter_sdk_root)
            for index, path in enumerate(_flutter_tool_pubspecs(flutter_sdk_root)):
                name = f"FLUTTER_PUBSPEC_{index}"
                parameters.append((name, str(path)))
                parameter = _sbpl_parameter(name)
                rules.append(f"(allow file-read-metadata file-test-existence (literal {parameter}))")
                rules.append(f"(allow file-read-metadata file-test-existence (path-ancestors {parameter}))")
    for index, path in enumerate(runtime_paths):
        parameter_name = f"RUNTIME_{index}"
        parameters.append((parameter_name, str(path)))
        parameter = _sbpl_parameter(parameter_name)
        rules.extend(
            [
                f"(allow file-read* file-map-executable (subpath {parameter}))",
                f"(allow process-exec (subpath {parameter}))",
                f"(allow process-exec-interpreter (subpath {parameter}))",
                f"(allow file-read-metadata file-test-existence (path-ancestors {parameter}))",
            ]
        )
    if flutter_cache_path is not None:
        parameters.append(("FLUTTER_CACHE", str(flutter_cache_path)))
        cache = _sbpl_parameter("FLUTTER_CACHE")
        # Warm Flutter startup updates the engine metadata by atomic rename and
        # takes the tool's cache lock. SDK upgrades must run outside validation.
        mutable = _sbpl_hash_string(
            r"/(engine[.]stamp([.]tmp[.][0-9]+)?|engine[.]realm|lockfile)$"
        )
        files = f'(regex (string-append "^" (regex-quote {cache}) {mutable}))'
        rules.extend(
            [
                f"(allow file-read-metadata file-test-existence (path-ancestors {cache}))",
                f"(deny file-write* (subpath {cache}))",
                "(allow file-write-data file-write-create file-write-unlink "
                f"(require-all {files} (vnode-type REGULAR-FILE)))",
            ]
        )
    # SBPL uses the last matching rule; keep these denials after all declared
    # directory allowances so they cannot be overridden by a readable scope.
    rules.extend(
        [
            f"(deny file-read* {forbidden})",
            f"(deny file-write* {forbidden})",
        ]
    )
    return "\n".join(rules), tuple(parameters)


def _tail_buffer(buffer: bytearray, data: bytes) -> None:
    buffer.extend(data)
    if len(buffer) > MAX_COMMAND_OUTPUT_CHARS:
        del buffer[:-MAX_COMMAND_OUTPUT_CHARS]


def _close_process_pipes(process: subprocess.Popen[bytes]) -> None:
    for stream in (process.stdout, process.stderr):
        if stream is None:
            continue
        try:
            stream.close()
        except OSError:
            pass


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except OSError:
        process.terminate()
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        process.kill()
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass


def _collect_process_output(
    process: subprocess.Popen[bytes], timeout: float
) -> CommandResult:
    streams = {
        stream: name
        for stream, name in (
            (process.stdout, "stdout"),
            (process.stderr, "stderr"),
        )
        if stream is not None
    }
    selector = selectors.DefaultSelector()
    for stream in streams:
        selector.register(stream, selectors.EVENT_READ, streams[stream])
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    deadline = time.monotonic() + timeout
    try:
        while streams:
            job = _job_control.get()
            if job is not None and job.cancel.is_set():
                raise _CommandCancelled
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            for key, _ in selector.select(min(remaining, 0.1)):
                stream = cast(BinaryIO, key.fileobj)
                data = os.read(stream.fileno(), 8192)
                if not data:
                    selector.unregister(stream)
                    streams.pop(stream, None)
                    stream.close()
                    continue
                _tail_buffer(buffers[key.data], data)
        while True:
            job = _job_control.get()
            if job is not None and job.cancel.is_set():
                raise _CommandCancelled
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            try:
                returncode = process.wait(timeout=min(remaining, 0.1))
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        selector.close()
    return CommandResult(
        returncode=returncode,
        stdout=bytes(buffers["stdout"]).decode("utf-8", errors="replace"),
        stderr=bytes(buffers["stderr"]).decode("utf-8", errors="replace"),
    )


class CommandSandbox:
    """OS-backed command isolation interface."""

    def run(
        self,
        argv: tuple[str, ...],
        *,
        sandbox_root: Path,
        access_policy: CommandAccessPolicy,
        environment: dict[str, str],
        timeout: float,
    ) -> CommandResult:
        raise NotImplementedError


class MacOSCommandSandbox(CommandSandbox):
    """Run commands inside a deny-by-default macOS sandbox profile."""

    def __init__(self, sandbox_exec: Path) -> None:
        self.sandbox_exec = sandbox_exec

    @classmethod
    def discover(cls) -> "MacOSCommandSandbox":
        if sys.platform != "darwin":
            raise AgentError("command sandbox is unavailable")
        sandbox_exec = shutil.which("sandbox-exec", path=os.defpath)
        if sandbox_exec is None:
            raise AgentError("command sandbox is unavailable")
        try:
            resolved = Path(sandbox_exec).resolve(strict=True)
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            raise AgentError("command sandbox is unavailable") from exc
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            raise AgentError("command sandbox is unavailable")
        true_executable = Path("/usr/bin/true")
        if not true_executable.is_file() or not os.access(true_executable, os.X_OK):
            raise AgentError("command sandbox is unavailable")
        with tempfile.TemporaryDirectory(prefix="qwen-sandbox-probe-") as directory:
            probe_root = Path(directory).resolve(strict=True)
            probe_policy = CommandAccessPolicy(
                readable_paths=(),
                writable_paths=(),
                scratch_path=probe_root,
                validation=False,
            )
            profile, parameters = _macos_sandbox_profile(
                probe_root, true_executable, probe_policy
            )
            command = [str(resolved)]
            for name, value in parameters:
                command.extend(["-D", f"{name}={value}"])
            command.extend(["-p", profile, str(true_executable)])
            try:
                probe = subprocess.run(
                    command,
                    cwd=probe_root,
                    env=_safe_environment(probe_root),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    shell=False,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise AgentError("command sandbox is unavailable") from exc
        if probe.returncode != 0:
            raise AgentError("command sandbox is unavailable")
        return cls(resolved)

    def run(
        self,
        argv: tuple[str, ...],
        *,
        sandbox_root: Path,
        access_policy: CommandAccessPolicy,
        environment: dict[str, str],
        timeout: float,
    ) -> CommandResult:
        executable = Path(argv[0])
        developer_directory = (
            _active_developer_directory() if access_policy.validation else None
        )
        command_environment = dict(environment)
        command_environment.pop("DEVELOPER_DIR", None)
        if access_policy.validation and _approved_flutter_sdk_paths(executable, sandbox_root):
            # Prefer the trusted Homebrew git over Apple's xcrun shim, which
            # needs writable state outside the command's scratch directory.
            brew_bin = "/opt/homebrew/bin"
            if Path(brew_bin, "git").is_file():
                command_environment["PATH"] = brew_bin + os.pathsep + command_environment["PATH"]
        if developer_directory is not None:
            command_environment["DEVELOPER_DIR"] = str(developer_directory)
        profile, parameters = _macos_sandbox_profile(
            sandbox_root,
            executable,
            access_policy,
            active_developer_directory=developer_directory,
        )
        command = [str(self.sandbox_exec)]
        for name, value in parameters:
            command.extend(["-D", f"{name}={value}"])
        command.extend(["-p", profile, *argv])
        try:
            process = subprocess.Popen(
                command,
                cwd=sandbox_root,
                env=command_environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                start_new_session=True,
            )
        except FileNotFoundError as exc:
            raise AgentError("command sandbox is unavailable") from exc
        except OSError as exc:
            raise AgentError("command sandbox setup failed") from exc
        try:
            result = _collect_process_output(process, timeout)
            if result.returncode == 71 and result.stderr.startswith("sandbox-exec:"):
                raise AgentError("command sandbox setup failed")
            return result
        except _CommandCancelled as exc:
            _terminate_process_group(process)
            _close_process_pipes(process)
            raise AgentError("command cancelled") from exc
        except TimeoutError as exc:
            _terminate_process_group(process)
            _close_process_pipes(process)
            raise AgentError("command timed out") from exc
        except (OSError, subprocess.TimeoutExpired) as exc:
            _terminate_process_group(process)
            _close_process_pipes(process)
            raise AgentError("command sandbox execution failed") from exc


def _discover_command_sandbox() -> CommandSandbox:
    return MacOSCommandSandbox.discover()


def _command_sandbox_available() -> bool:
    try:
        _discover_command_sandbox()
    except AgentError:
        return False
    return True


def _task_id(value: str | None = None) -> str | None:
    return validate_task_id(value) if value is not None else None


def _repair_budget_store() -> RepairBudgetStore:
    """Return the host-owned store; model sandboxes never receive its path."""
    return RepairBudgetStore()


def _sandbox_basename(sandbox: str | Path) -> str:
    name = Path(sandbox).name
    return name or "sandbox"


def _request_list(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise AgentError(f"{field} must be an array of strings")
    return value


def _dedupe_preserving_order(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _validate_agent_request_inputs(
    task: str,
    sandbox: str | Path,
    allow: Any,
    read_only: Any,
    allowed_commands: Any,
    validation_commands: Any,
    validation_read_paths: Any,
    validation_output_paths: Any,
    validation_failure: Any,
) -> tuple[
    str,
    str,
    list[str],
    list[str],
    list[str],
    list[str],
    list[str],
    list[str],
    str | None,
]:
    task = _validate_task_text(task)
    sandbox_value = validate_text(
        str(sandbox) if isinstance(sandbox, Path) else sandbox,
        field="sandbox",
        max_bytes=MAX_PATH_BYTES,
        max_chars=MAX_PATH_CHARS,
        code="PATH_TOO_LONG",
    )
    allow_values = validate_string_list(
        _request_list(allow, "allow"),
        field="allow",
        max_items=MAX_ALLOW_SCOPES,
        count_code="TOO_MANY_ALLOW_SCOPES",
        item_kind="path",
        max_bytes=MAX_PATH_BYTES,
        max_chars=MAX_PATH_CHARS,
    )
    read_only_values = validate_string_list(
        _request_list(read_only if read_only is not None else [], "read_only"),
        field="read_only",
        max_items=MAX_READ_ONLY_SCOPES,
        count_code="TOO_MANY_READ_ONLY_SCOPES",
        item_kind="path",
        max_bytes=MAX_PATH_BYTES,
        max_chars=MAX_PATH_CHARS,
    )
    allowed_command_values = validate_string_list(
        _request_list(
            allowed_commands if allowed_commands is not None else [],
            "allowed_commands",
        ),
        field="allowed_commands",
        max_items=MAX_ALLOWED_COMMANDS,
        count_code="TOO_MANY_COMMANDS",
        item_kind="command",
        max_bytes=MAX_COMMAND_BYTES,
        max_chars=MAX_COMMAND_CHARS,
    )
    validation_command_values = validate_string_list(
        _request_list(
            validation_commands if validation_commands is not None else [],
            "validation_commands",
        ),
        field="validation_commands",
        max_items=MAX_VALIDATION_COMMANDS,
        count_code="TOO_MANY_VALIDATION_COMMANDS",
        item_kind="command",
        max_bytes=MAX_COMMAND_BYTES,
        max_chars=MAX_COMMAND_CHARS,
    )
    validation_read_values = validate_string_list(
        _request_list(
            validation_read_paths
            if validation_read_paths is not None
            else [],
            "validation_read_paths",
        ),
        field="validation_read_paths",
        max_items=MAX_VALIDATION_READ_PATHS,
        count_code="TOO_MANY_VALIDATION_READ_PATHS",
        item_kind="path",
        max_bytes=MAX_PATH_BYTES,
        max_chars=MAX_PATH_CHARS,
    )
    validation_output_values = validate_string_list(
        _request_list(
            validation_output_paths
            if validation_output_paths is not None
            else [],
            "validation_output_paths",
        ),
        field="validation_output_paths",
        max_items=MAX_VALIDATION_OUTPUT_PATHS,
        count_code="TOO_MANY_VALIDATION_OUTPUT_PATHS",
        item_kind="path",
        max_bytes=MAX_PATH_BYTES,
        max_chars=MAX_PATH_CHARS,
    )
    if validation_failure is not None:
        validation_failure = validate_text(
            validation_failure,
            field="validation_failure",
            max_bytes=MAX_VALIDATION_FAILURE_BYTES,
            max_chars=MAX_VALIDATION_FAILURE_CHARS,
            code="VALIDATION_FAILURE_TOO_LARGE",
        )
    return (
        task,
        sandbox_value,
        _dedupe_preserving_order(allow_values),
        _dedupe_preserving_order(read_only_values),
        _dedupe_preserving_order(allowed_command_values),
        validation_command_values,
        _dedupe_preserving_order(validation_read_values),
        _dedupe_preserving_order(validation_output_values),
        validation_failure,
    )


def _safe_metadata(value: Any) -> str:
    if isinstance(value, str):
        return " ".join(value.split())[:160]
    return str(value)


def _diagnostic(
    task_id: str,
    sandbox_name: str,
    stage: str,
    status: str,
    **metadata: Any,
) -> None:
    job = _job_control.get()
    if job is not None and stage != "DONE":
        job.last_stage = stage
        if isinstance(metadata.get("model_call"), int):
            job.model_calls = max(job.model_calls, metadata["model_call"])
        if stage == "ACTION_EXECUTE":
            job.actions += 1
    fields = [
        f"task_id={_safe_metadata(task_id)}",
        f"sandbox={_safe_metadata(sandbox_name)}",
        f"stage={stage}",
        f"status={status}",
    ]
    for name, value in metadata.items():
        if value is not None:
            fields.append(f"{name}={_safe_metadata(value)}")
    print("[qwen-agent] " + " ".join(fields), file=sys.stderr, flush=True)


def _error_kind(exc: BaseException, *, stage: str) -> str:
    if isinstance(exc, InputLimitError):
        return exc.code.lower()
    if isinstance(exc, RepairBudgetExhausted):
        return "validation_repair_limit"
    if isinstance(exc, RepairBudgetBlocked):
        if exc.reason == "repair_budget_exhausted":
            return "validation_repair_limit"
        if exc.reason == "agent_infrastructure_error":
            return "agent_infrastructure_error"
        return "validation_infrastructure_error"
    if isinstance(exc, RepairBudgetCompleted):
        return "task_already_completed"
    if isinstance(exc, RepairBudgetIdentityError):
        return "task_identity_mismatch"
    if isinstance(exc, RepairBudgetStorageError):
        return "repair_budget_infrastructure_error"
    if isinstance(exc, RepairBudgetError):
        return "repair_budget_infrastructure_error"
    message = str(exc).lower()
    for endpoint_kind in (
        "endpoint_not_configured",
        "endpoint_invalid_url",
        "endpoint_invalid_scheme",
        "endpoint_credentials_not_allowed",
        "endpoint_query_fragment_not_allowed",
        "endpoint_remote_not_allowed",
    ):
        if endpoint_kind in message:
            return endpoint_kind
    for agent_kind in (
        "agent_discovery_limit",
        "agent_done_without_repair",
    ):
        if agent_kind in message:
            return agent_kind.removeprefix("agent_")
    for stream_kind in (
        "generation_deadline",
        "agent_generation_deadline",
        "generation_connect_timeout",
        "generation_pool_timeout",
        "generation_connect_error",
        "generation_read_timeout",
        "generation_write_timeout",
        "generation_read_error",
        "generation_protocol_error",
        "agent_generation_connect_timeout",
        "agent_generation_pool_timeout",
        "agent_generation_connect_error",
        "agent_generation_read_timeout",
        "agent_generation_write_timeout",
        "agent_generation_read_error",
        "agent_generation_protocol_error",
        "generation_stream_limit",
        "generation_event_limit",
        "generation_event_size_limit",
        "generation_output_limit",
        "generation_reasoning_limit",
        "generation_malformed",
        "agent_generation_stream",
    ):
        if stream_kind in message:
            return stream_kind
    if "timeout" in message:
        return "timeout"
    if "http_error" in message or " status=" in message:
        return "http_error"
    if "connect" in message or "unreachable" in message:
        return "endpoint_unreachable"
    if "not valid json" in message:
        return "invalid_json"
    if "action limit" in message or "action_limit" in message:
        return "action_limit"
    if "validation infrastructure" in message or "validation_infrastructure" in message:
        return "validation_infrastructure_error"
    if "validation repair limit" in message or "validation_repair_limit" in message:
        return "validation_repair_limit"
    if "validation limit" in message or "validation_limit" in message:
        return "validation_limit"
    if stage == "ACTION_VALIDATE":
        return "action_invalid"
    return type(exc).__name__.lower()


_AGENT_INFRASTRUCTURE_ERROR_KINDS = {
    "agent_infrastructure_error",
    "endpoint_not_configured",
    "endpoint_invalid_url",
    "endpoint_invalid_scheme",
    "endpoint_credentials_not_allowed",
    "endpoint_query_fragment_not_allowed",
    "endpoint_remote_not_allowed",
    "endpoint_unreachable",
    "timeout",
    "http_error",
    "generation_deadline",
    "agent_generation_deadline",
    "generation_connect_timeout",
    "generation_pool_timeout",
    "generation_connect_error",
    "generation_read_timeout",
    "generation_write_timeout",
    "generation_read_error",
    "agent_generation_connect_timeout",
    "agent_generation_pool_timeout",
    "agent_generation_connect_error",
    "agent_generation_read_timeout",
    "agent_generation_write_timeout",
    "agent_generation_read_error",
}


def _is_agent_infrastructure_error(kind: str, stage: str) -> bool:
    return (
        stage == "ENDPOINT_CONNECT"
        or kind in _AGENT_INFRASTRUCTURE_ERROR_KINDS
    )


def _validate_task_text(task: str) -> str:
    task = validate_text(
        task,
        field="task",
        max_bytes=MAX_TASK_BYTES,
        max_chars=MAX_TASK_CHARS,
        code="TASK_TOO_LARGE",
    )
    if not task.strip():
        raise AgentError("task must not be empty")
    return task


def _json_schema_type_matches(value: Any, schema: dict[str, Any]) -> bool:
    value_type = schema.get("type")
    if value_type == "string":
        return isinstance(value, str)
    if value_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if value_type == "array":
        if not isinstance(value, list):
            return False
        item_schema = schema.get("items")
        return item_schema is None or all(
            _json_schema_type_matches(item, item_schema) for item in value
        )
    if value_type == "object":
        return isinstance(value, dict)
    if value_type == "boolean":
        return isinstance(value, bool)
    if value_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
        )
    return True


def _validate_action_shape(value: dict[str, Any]) -> None:
    action_name = value.get("action")
    alternatives = (
        AGENT_RESPONSE_FORMAT.get("json_schema", {})
        .get("schema", {})
        .get("oneOf", [])
    )
    matching = [
        item
        for item in alternatives
        if isinstance(item, dict)
        and isinstance(item.get("properties"), dict)
        and isinstance(item["properties"].get("action"), dict)
        and action_name in item["properties"]["action"].get("enum", [])
    ]
    if len(matching) != 1:
        raise AgentError(f"unsupported action: {action_name!r}")

    alternative = matching[0]
    properties = alternative.get("properties", {})
    required = alternative.get("required", [])
    missing = [field for field in required if field not in value]
    if missing:
        raise AgentError(
            f"{action_name} action is missing required field: {missing[0]}"
        )
    if alternative.get("additionalProperties") is False:
        extra = sorted(set(value) - set(properties))
        if extra:
            raise AgentError(
                f"{action_name} action has unsupported field: {extra[0]}"
            )
    for field, field_value in value.items():
        field_schema = properties.get(field)
        if not isinstance(field_schema, dict):
            continue
        if not _json_schema_type_matches(field_value, field_schema):
            raise AgentError(
                f"{action_name} action field {field} must be "
                f"{field_schema.get('type', 'valid')}"
            )
        allowed_values = field_schema.get("enum")
        if allowed_values is not None and field_value not in allowed_values:
            raise AgentError(
                f"{action_name} action field {field} has an unsupported value"
            )


def parse_action(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise AgentError("model returned an empty action")
    if len(text) > MAX_ACTION_TEXT_CHARS:
        raise AgentError("model action exceeds size limit")
    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if len(lines) < 3 or lines[0].strip().lower() not in {"```", "```json"}:
            raise AgentError("model action fence is not valid JSON")
        if lines[-1].strip() != "```":
            raise AgentError("model action fence is not closed")
        candidate = "\n".join(lines[1:-1]).strip()
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise AgentError("model action is not valid JSON") from exc
    if not isinstance(value, dict):
        raise AgentError("model action must be a JSON object")
    if not isinstance(value.get("action"), str):
        raise AgentError("model action is missing an action name")
    _validate_action_shape(value)
    return value


async def _parse_agent_stream(
    response: httpx.Response,
    *,
    started: float,
    attempts: int,
    http_status: int,
    response_format_warning: bool = False,
    limits: StreamLimits | None = None,
) -> AgentGeneration:
    limits = limits or StreamLimits(
        max_stream_bytes=MAX_STREAM_BYTES,
        max_events=MAX_STREAM_EVENTS,
        max_event_bytes=MAX_SSE_EVENT_BYTES,
        max_final_chars=MAX_ACTION_TEXT_CHARS,
        max_final_bytes=MAX_ACTION_TEXT_BYTES,
        max_reasoning_chars=MAX_REASONING_CONTENT_CHARS,
        max_reasoning_bytes=MAX_REASONING_CONTENT_BYTES,
    )
    parser = BoundedSSEParser(limits)
    final_parts: list[str] = []
    final_content_chars = 0
    final_content_bytes = 0
    reasoning_chars = 0
    reasoning_content_bytes = 0
    completion_tokens: int | None = None
    prompt_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    first_token_ms: int | None = None
    reasoning_usage_invalid = False
    finish_reason: Any = None
    done_received = False
    try:
        async for data in parser.iter_data(response):
            if data.strip() == "[DONE]":
                done_received = True
                break
            try:
                payload = httpx.Response(200, text=data).json()
            except (json.JSONDecodeError, ValueError) as exc:
                raise RuntimeError(
                    "AGENT_GENERATION_MALFORMED: invalid SSE JSON"
                ) from exc
            if not isinstance(payload, dict):
                raise RuntimeError(
                    "AGENT_GENERATION_MALFORMED: event is not an object"
                )
            usage = payload.get("usage")
            if isinstance(usage, dict):
                details = usage.get("completion_tokens_details")
                if isinstance(details, dict):
                    count = details.get("reasoning_tokens")
                    if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                        reasoning_tokens = count
                    elif "reasoning_tokens" in details:
                        reasoning_usage_invalid = True
                for field_name in (
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                ):
                    count = usage.get(field_name)
                    if (
                        isinstance(count, int)
                        and not isinstance(count, bool)
                        and count >= 0
                    ):
                        if field_name == "prompt_tokens":
                            prompt_tokens = count
                        elif field_name == "completion_tokens":
                            completion_tokens = count
                        else:
                            total_tokens = count
            choices = payload.get("choices")
            if choices == []:
                usage = payload.get("usage")
                has_usage = isinstance(usage, dict) and any(
                    isinstance(usage.get(name), int)
                    and not isinstance(usage.get(name), bool)
                    and usage[name] >= 0
                    for name in ("prompt_tokens", "completion_tokens", "total_tokens")
                )
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens_details"), dict):
                    reasoning_count = usage["completion_tokens_details"].get("reasoning_tokens")
                    has_usage = has_usage or (
                        isinstance(reasoning_count, int)
                        and not isinstance(reasoning_count, bool)
                        and reasoning_count >= 0
                    )
                metadata_id = payload.get("id")
                has_chunk_metadata = (
                    isinstance(metadata_id, str)
                    and bool(metadata_id)
                    and any(name in payload for name in ("object", "created", "model"))
                )
                if has_usage or has_chunk_metadata:
                    continue
                raise RuntimeError(
                    "AGENT_GENERATION_MALFORMED: missing streamed choice"
                )
            if (
                not isinstance(choices, list)
                or not choices
                or not isinstance(choices[0], dict)
            ):
                raise RuntimeError(
                    "AGENT_GENERATION_MALFORMED: missing streamed choice"
                )
            choice = choices[0]
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                raise RuntimeError("AGENT_GENERATION_MALFORMED: missing delta")
            if first_token_ms is None and any(
                isinstance(delta.get(key), str) and delta[key]
                for key in ("content", "text", "output_text", "reasoning_content")
            ):
                first_token_ms = _elapsed_ms(started)
            if "content" in delta:
                text, final_content_chars, final_content_bytes = _bounded_stream_text(
                    delta["content"],
                    "delta.content",
                    current_chars=final_content_chars,
                    current_bytes=final_content_bytes,
                    max_chars=limits.max_final_chars,
                    max_bytes=limits.max_final_bytes,
                    code="GENERATION_OUTPUT_LIMIT",
                )
                final_parts.append(text)
            for alternate in ("text", "output_text"):
                if alternate in delta:
                    text, final_content_chars, final_content_bytes = _bounded_stream_text(
                        delta[alternate],
                        f"delta.{alternate}",
                        current_chars=final_content_chars,
                        current_bytes=final_content_bytes,
                        max_chars=limits.max_final_chars,
                        max_bytes=limits.max_final_bytes,
                        code="GENERATION_OUTPUT_LIMIT",
                    )
                    final_parts.append(text)
            if "reasoning_content" in delta:
                _text, reasoning_chars, reasoning_content_bytes = _bounded_stream_text(
                    delta["reasoning_content"],
                    "delta.reasoning_content",
                    current_chars=reasoning_chars,
                    current_bytes=reasoning_content_bytes,
                    max_chars=limits.max_reasoning_chars,
                    max_bytes=limits.max_reasoning_bytes,
                    code="GENERATION_REASONING_LIMIT",
                )
        if not done_received:
            _retry_telemetry(
                operation="generation",
                method="POST",
                attempt=attempts,
                error_kind="unexpected_close",
                retry=False,
            )
            raise RuntimeError(
                f"AGENT_GENERATION_UNEXPECTED_CLOSE attempts={attempts} "
                f"events={parser.event_count}"
            )
    except StreamLimitError as exc:
        _retry_telemetry(
            operation="generation",
            method="POST",
            attempt=attempts,
            error_kind=exc.code.lower(),
            retry=False,
        )
        raise
    except RuntimeError as exc:
        if str(exc).startswith("GENERATION_MALFORMED"):
            _retry_telemetry(
                operation="generation",
                method="POST",
                attempt=attempts,
                error_kind="malformed_sse",
                retry=False,
            )
            raise RuntimeError("AGENT_GENERATION_MALFORMED: invalid SSE stream") from exc
        raise
    except httpx.ReadTimeout as exc:
        _retry_telemetry(
            operation="generation",
            method="POST",
            attempt=attempts,
            error_kind="read_timeout",
            retry=False,
        )
        raise RuntimeError(
            f"AGENT_GENERATION_READ_TIMEOUT attempts={attempts} "
            f"events={parser.event_count}"
        ) from exc
    except httpx.HTTPError as exc:
        error_kind = _transport_error_kind(exc)
        _retry_telemetry(
            operation="generation",
            method="POST",
            attempt=attempts,
            error_kind=error_kind,
            retry=False,
        )
        raise RuntimeError(
            f"AGENT_GENERATION_{error_kind.upper()} attempts={attempts} "
            f"events={parser.event_count}"
        ) from exc

    elapsed_ms = _elapsed_ms(started)
    stats = _metadata(
        attempts=attempts,
        events=parser.event_count,
        stream_bytes=parser.stream_bytes,
        finish_reason=finish_reason,
        completion_tokens=completion_tokens,
        reasoning_content_chars=reasoning_chars,
        reasoning_content_bytes=reasoning_content_bytes,
        final_content_chars=final_content_chars,
        final_content_bytes=final_content_bytes,
        elapsed_ms=elapsed_ms,
    )
    if finish_reason == "length":
        raise RuntimeError("GENERATION_LENGTH " + stats)
    final_text = "".join(final_parts).strip()
    if not final_text:
        raise RuntimeError("AGENT_GENERATION_EMPTY_FINAL " + stats)
    return AgentGeneration(
        final_text,
        completion_tokens,
        reasoning_chars,
        elapsed_ms,
        response_chars=len(final_text),
        finish_reason=finish_reason,
        http_status=http_status,
        stream_bytes=parser.stream_bytes,
        event_count=parser.event_count,
        final_content_bytes=final_content_bytes,
        reasoning_content_bytes=reasoning_content_bytes,
        prompt_tokens=prompt_tokens,
        total_tokens=total_tokens,
        response_format_warning=response_format_warning,
        first_token_ms=first_token_ms,
        reasoning_tokens=None if reasoning_usage_invalid else reasoning_tokens,
    )


class AgentGenerationHTTPError(RuntimeError):
    def __init__(self, message: str, status_code: int, model: str) -> None:
        self.memory_hint = _generation_memory_hint(status_code, model)
        super().__init__(message + self.memory_hint)


async def _generate_agent_turn(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    require_edit: bool = False,
    editable_file_paths: Iterable[str] | None = None,
    repair_read_path: str | None = None,
    profile: str = "non-thinking",
    sleep: Any = asyncio.sleep,
) -> AgentGeneration:
    from qwen_agent_profiles import apply_profile_payload

    started = time.monotonic()
    response_format = (
        _edit_response_format_for_paths(
            editable_file_paths,
            repair_read_path=repair_read_path,
        )
        if require_edit
        else AGENT_RESPONSE_FORMAT
    )
    token_caps = (MAX_OUTPUT_TOKENS, 2048)
    prefill_memory_retries = 0
    generation_request_attempts = 0
    try:
        async with asyncio.timeout(MAX_GENERATION_SECONDS):
            for token_cap_index, token_cap in enumerate(token_caps):
                response, attempts = await _start_generation_request(
                    client,
                    f"{base_url}/chat/completions",
                    json=apply_profile_payload({
                        "model": model,
                        "messages": messages,
                        "max_tokens": token_cap,
                        "temperature": TEMPERATURE,
                        "top_p": TOP_P,
                        "top_k": TOP_K,
                        "presence_penalty": PRESENCE_PENALTY,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "response_format": response_format,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }, profile),
                    error_prefix="AGENT_GENERATION",
                    sleep=sleep,
                )
                generation_request_attempts += attempts
                try:
                    if not 200 <= response.status_code < 300:
                        excerpt = await _read_bounded_response_excerpt(response)
                        is_prefill_memory_error = (
                            "prefill_memory_exceeded" in excerpt.casefold()
                        )
                        should_retry = (
                            is_prefill_memory_error
                            and token_cap_index + 1 < len(token_caps)
                        )
                        _retry_telemetry(
                            operation="generation",
                            method="POST",
                            attempt=generation_request_attempts,
                            error_kind=(
                                "prefill_memory_exceeded"
                                if is_prefill_memory_error
                                else "http_status"
                            ),
                            retry=should_retry,
                        )
                        if should_retry:
                            prefill_memory_retries += 1
                            continue
                        raise AgentGenerationHTTPError(
                            f"AGENT_GENERATION_HTTP attempts="
                            f"{generation_request_attempts} "
                            f"generation_token_cap={token_cap} "
                            f"prefill_memory_retries={prefill_memory_retries} "
                            f"status={response.status_code}: {excerpt}",
                            response.status_code,
                            model,
                        )
                    warning_header = response.headers.get("warning", "").casefold()
                    response_format_warning = bool(
                        "response_format" in warning_header
                        and (
                            "not enforced" in warning_header
                            or "not schema-enforced" in warning_header
                        )
                    )
                    generation = await _parse_agent_stream(
                        response,
                        started=started,
                        attempts=generation_request_attempts,
                        http_status=response.status_code,
                        response_format_warning=response_format_warning,
                    )
                    return replace(
                        generation,
                        generation_request_attempts=generation_request_attempts,
                        generation_token_cap=token_cap,
                        prefill_memory_retries=prefill_memory_retries,
                    )
                finally:
                    await response.aclose()
            raise AssertionError("generation token-cap retry loop exhausted")
    except TimeoutError as exc:
        _retry_telemetry(
            operation="generation",
            method="POST",
            attempt=1,
            error_kind="generation_deadline",
            retry=False,
        )
        raise RuntimeError(
            f"AGENT_GENERATION_DEADLINE limit_seconds={MAX_GENERATION_SECONDS} "
            f"elapsed_ms={_elapsed_ms(started)}"
        ) from exc


def _protocol_result(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def _action_trace_metadata(
    action: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any]:
    """Return useful per-action telemetry without logging source contents."""
    action_json = json.dumps(
        action, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    result_json = _protocol_result(result)
    target = {
        key: action[key]
        for key in ("path", "paths", "query", "command")
        if key in action
    }
    target_json = json.dumps(
        target, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    path = result.get("path", action.get("path"))
    paths = action.get("paths")
    safe_paths = (
        [value for value in paths[:50] if isinstance(value, str)]
        if isinstance(paths, list)
        else None
    )
    return {
        "path": path if isinstance(path, str) else None,
        "paths": safe_paths,
        "action_sha256": hashlib.sha256(action_json.encode("utf-8")).hexdigest()[:16],
        "target_sha256": hashlib.sha256(target_json.encode("utf-8")).hexdigest()[:16],
        "result_sha256": hashlib.sha256(result_json.encode("utf-8")).hexdigest()[:16],
        "action_bytes": len(action_json.encode("utf-8")),
        "result_bytes": len(result_json.encode("utf-8")),
        "result_ok": result.get("ok") if isinstance(result.get("ok"), bool) else None,
        "returncode": result.get("returncode")
        if isinstance(result.get("returncode"), int)
        and not isinstance(result.get("returncode"), bool)
        else None,
    }


def _aggregate_token_count(
    values: list[int | None], model_calls: int
) -> int | None:
    """Return a total only when every model response reported that token field."""
    if (
        model_calls == 0
        or len(values) != model_calls
        or any(value is None for value in values)
    ):
        return None
    return sum(value for value in values if value is not None)


async def run_qwen_agent(
    task: str,
    sandbox: str | Path,
    allow: list[str],
    *,
    read_only: list[str] | None = None,
    allowed_commands: list[str] | None = None,
    validation_commands: list[str] | None = None,
    post_edit_commands: list[str] | None = None,
    validation_read_paths: list[str] | None = None,
    validation_output_paths: list[str] | None = None,
    validation_failure: str | None = None,
    max_actions: int = MAX_AGENT_ACTIONS,
    resume: bool = False,
    task_id: str | None = None,
    job_timeout_seconds: float = DEFAULT_JOB_TIMEOUT_SECONDS,
    profile: str = "non-thinking",
    _on_validated: Callable[[], Any] | None = None,
    _validation_loopback_ports: tuple[int, ...] = (),
    _validation_loopback: bool = False,
    _validation_loopback_deny_ports: tuple[int, ...] = (),
) -> AgentResult:
    from qwen_agent_profiles import normalize_profile

    profile = normalize_profile(profile)
    if (isinstance(job_timeout_seconds, bool)
            or not isinstance(job_timeout_seconds, (int, float))
            or not 0 < job_timeout_seconds <= MAX_JOB_TIMEOUT_SECONDS):
        raise AgentError("job_timeout_seconds must be greater than 0 and at most 3600")
    started = time.monotonic()
    # Preserve request-limit validation before touching the filesystem or lock.
    _validate_agent_request_inputs(
        task, sandbox, allow, read_only if read_only is not None else [],
        allowed_commands if allowed_commands is not None else [],
        validation_commands if validation_commands is not None else [],
        validation_read_paths if validation_read_paths is not None else [],
        validation_output_paths if validation_output_paths is not None else [],
        validation_failure,
    )
    if post_edit_commands is not None:
        validate_string_list(
            _request_list(post_edit_commands, "post_edit_commands"),
            field="post_edit_commands", max_items=MAX_VALIDATION_COMMANDS,
            count_code="TOO_MANY_VALIDATION_COMMANDS", item_kind="command",
            max_bytes=MAX_COMMAND_BYTES, max_chars=MAX_COMMAND_CHARS,
        )
    if isinstance(max_actions, bool) or not isinstance(max_actions, int) or not 1 <= max_actions <= 100:
        raise AgentError("max_actions must be an integer between 1 and 100")
    if not isinstance(resume, bool):
        raise AgentError("resume must be a boolean")
    root = Path(sandbox).expanduser().resolve(strict=True)
    descriptor = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AgentError("sandbox is already in use") from exc
        job = JobControl(task_id or "unassigned", str(root), threading.Event())
        with _job_statuses_lock:
            _job_statuses[job.sandbox] = job
        token = _job_control.set(job)
        try:
            try:
                remaining = job_timeout_seconds - (time.monotonic() - started)
                deadline = asyncio.timeout(max(0, remaining))
                job.deadline = deadline
                async with deadline:
                    result = await _run_qwen_agent_impl(
                        task, root, allow, read_only=read_only,
                        allowed_commands=allowed_commands,
                        validation_commands=validation_commands,
                        post_edit_commands=post_edit_commands,
                        validation_read_paths=validation_read_paths,
                        validation_output_paths=validation_output_paths,
                        validation_failure=validation_failure,
                        max_actions=max_actions, resume=resume, profile=profile,
                        _validation_loopback_ports=_validation_loopback_ports,
                        _validation_loopback=_validation_loopback,
                        _validation_loopback_deny_ports=_validation_loopback_deny_ports,
                        task_id=task_id,
                    )
                    if result.validated and result.status == "validated" and _on_validated is not None:
                        await _run_blocking(_on_validated)
                job.status = result.status
                return replace(result, task_id=job.task_id, last_stage=job.last_stage,
                               resumable=job.resumable)
            except TimeoutError:
                if not deadline.expired():
                    job.status = "failed"
                    raise
                job.status = "timed_out"
                return AgentResult(
                    status="timed_out", actions=job.actions,
                    files_changed=sorted(job.agent.changed_paths) if job.agent else [],
                    model_calls=job.model_calls,
                    completion_tokens=None, reasoning_chars=0,
                    elapsed_ms=_elapsed_ms(started),
                    read_bytes=job.agent.read_bytes if job.agent else 0,
                    write_bytes=job.agent.write_bytes if job.agent else 0,
                    task_id=job.task_id, last_stage=job.last_stage,
                    resumable=job.resumable,
                )
            except AgentExecutionFailure as exc:
                job.status = exc.result.status
                exc.result = replace(exc.result, last_stage=job.last_stage,
                                     resumable=job.resumable and exc.result.status != "infrastructure_error")
                raise
            except asyncio.CancelledError:
                job.mark_cancelled()
                raise
            except Exception:
                job.status = "failed"
                raise
        finally:
            _job_control.reset(token)
    finally:
        os.close(descriptor)


async def _run_qwen_agent_impl(
    task: str,
    sandbox: str | Path,
    allow: list[str],
    *,
    read_only: list[str] | None = None,
    allowed_commands: list[str] | None = None,
    validation_commands: list[str] | None = None,
    post_edit_commands: list[str] | None = None,
    validation_read_paths: list[str] | None = None,
    validation_output_paths: list[str] | None = None,
    validation_failure: str | None = None,
    max_actions: int = MAX_AGENT_ACTIONS,
    resume: bool = False,
    profile: str = "non-thinking",
    _validation_loopback_ports: tuple[int, ...] = (),
    _validation_loopback: bool = False,
    _validation_loopback_deny_ports: tuple[int, ...] = (),
    task_id: str | None = None,
) -> AgentResult:
    job = _job_control.get()
    requested_task_id = _task_id(task_id)
    task_id = requested_task_id or "unassigned"
    repair_budget_store = _repair_budget_store()
    sandbox_name = "sandbox"
    started = time.monotonic()
    current_stage = "PRECHECK"
    model_calls = 0
    prompt_token_counts: list[int | None] = []
    completion_token_counts: list[int | None] = []
    total_token_counts: list[int | None] = []
    reasoning_token_counts: list[int | None] = []
    first_token_ms: int | None = None
    response_parse_errors = 0
    reasoning_chars = 0
    response_format_warnings = 0
    generation_request_attempts = 0
    prefill_memory_retries = 0
    protocol_errors = 0
    protocol_error_streak = 0
    post_edit_validation_runs = 0
    post_edit_validation_failures = 0
    file_edit_actions = 0
    repair_count = 0
    repair_reservation_pending = False
    repair_required_before_model = False
    agent: SandboxAgent | None = None
    validation_policy: ValidationPolicy | None = None
    validation_state: ValidationState | None = None
    model: str | None = None
    pending_repair_read_path: str | None = None
    progress_guard = ActionProgressGuard()

    def token_metrics() -> dict[str, Any]:
        return {
            "prompt_tokens": _aggregate_token_count(prompt_token_counts, model_calls),
            "completion_tokens": _aggregate_token_count(
                completion_token_counts, model_calls
            ),
            "total_tokens": _aggregate_token_count(total_token_counts, model_calls),
            "reasoning_tokens": _aggregate_token_count(reasoning_token_counts, model_calls),
            "first_token_ms": first_token_ms,
            "response_parse_errors": response_parse_errors,
            "response_format_warnings": response_format_warnings,
            "generation_request_attempts": generation_request_attempts,
            "prefill_memory_retries": prefill_memory_retries,
        }

    def reserve_code_repair() -> None:
        nonlocal current_stage, repair_count, repair_reservation_pending
        if not isinstance(task_id, str):
            current_stage = "VALIDATION_INFRASTRUCTURE_ERROR"
            raise RepairBudgetStorageError(
                "host task identity is unavailable for repair accounting"
            )
        try:
            repair_count = repair_budget_store.reserve_repair(task_id)
            repair_reservation_pending = True
        except RepairBudgetExhausted:
            current_stage = "VALIDATION_REPAIR_LIMIT"
            raise
        except RepairBudgetBlocked as exc:
            try:
                repair_count = repair_budget_store.snapshot(task_id).repairs_used
            except RepairBudgetStorageError:
                current_stage = "VALIDATION_INFRASTRUCTURE_ERROR"
                raise
            current_stage = (
                "VALIDATION_REPAIR_LIMIT"
                if exc.reason == "repair_budget_exhausted"
                else "VALIDATION_INFRASTRUCTURE_ERROR"
            )
            raise
        except RepairBudgetStorageError:
            current_stage = "VALIDATION_INFRASTRUCTURE_ERROR"
            raise

    try:
        (
            task,
            sandbox,
            allow,
            read_only_values,
            allowed_command_values,
            validation_command_values,
            validation_read_values,
            validation_output_values,
            validation_failure,
        ) = _validate_agent_request_inputs(
            task,
            sandbox,
            allow,
            read_only if read_only is not None else [],
            allowed_commands if allowed_commands is not None else [],
            validation_commands if validation_commands is not None else [],
            validation_read_paths if validation_read_paths is not None else [],
            validation_output_paths
            if validation_output_paths is not None
            else [],
            validation_failure,
        )
        post_edit_values = None if post_edit_commands is None else validate_string_list(
            _request_list(post_edit_commands, "post_edit_commands"),
            field="post_edit_commands",
            max_items=MAX_VALIDATION_COMMANDS,
            count_code="TOO_MANY_VALIDATION_COMMANDS",
            item_kind="command",
            max_bytes=MAX_COMMAND_BYTES,
            max_chars=MAX_COMMAND_CHARS,
        )
        if isinstance(max_actions, bool) or not isinstance(max_actions, int):
            raise AgentError("max_actions must be an integer")
        if not 1 <= max_actions <= 100:
            raise AgentError("max_actions must be between 1 and 100")
        if not isinstance(resume, bool):
            raise AgentError("resume must be a boolean")
        ensure_request_budget(
            {
                "task": task,
                "sandbox": sandbox,
                "allow": allow,
                "read_only": read_only_values,
                "allowed_commands": allowed_command_values,
                "validation_commands": validation_command_values,
                "post_edit_commands": post_edit_values,
                "validation_read_paths": validation_read_values,
                "validation_output_paths": validation_output_values,
                "validation_failure": validation_failure,
                "max_actions": max_actions,
                "resume": resume,
            }
        )
        task_id = repair_budget_store.assign_task_id(sandbox, requested_task_id)
        if job is not None:
            job.task_id = task_id
        sandbox_name = _sandbox_basename(sandbox)
        _diagnostic(task_id, sandbox_name, "PRECHECK", "start")

        agent = SandboxAgent(
            sandbox,
            allow,
            read_only=read_only_values,
            allowed_commands=allowed_command_values,
            validation_read_paths=validation_read_values,
            validation_output_paths=validation_output_values,
            _validation_loopback_ports=_validation_loopback_ports,
            _validation_loopback=_validation_loopback,
            _validation_loopback_deny_ports=_validation_loopback_deny_ports,
        )
        if job is not None:
            job.agent = agent
        _diagnostic(
            task_id,
            sandbox_name,
            "PRECHECK",
            "ok",
            writable_scopes=len(allow),
            read_only_scopes=len(read_only_values),
        )
        validation_policy = ValidationPolicy.from_commands(validation_command_values)
        post_edit_policy = ValidationPolicy.from_commands(
            validation_command_values if post_edit_values is None else post_edit_values
        )
        if post_edit_policy.commands and not validation_policy.commands:
            raise AgentError("post-edit commands require a final validation command")
        if (validation_read_values or validation_output_values) and not validation_policy.commands:
            raise AgentError(
                "validation read/output paths require a validation command"
            )
        if resume and not validation_policy.commands:
            raise AgentError("resume requires at least one host validation command")
        if job is not None:
            job.resumable = bool(validation_policy.commands)
        try:
            budget_snapshot = repair_budget_store.start_task(
                task_id, allow_exhausted_resume=resume
            )
        except RepairBudgetExhausted:
            try:
                repair_count = repair_budget_store.snapshot(task_id).repairs_used
            except RepairBudgetStorageError:
                current_stage = "VALIDATION_INFRASTRUCTURE_ERROR"
                raise
            current_stage = "VALIDATION_REPAIR_LIMIT"
            raise
        except RepairBudgetBlocked as exc:
            try:
                repair_count = repair_budget_store.snapshot(task_id).repairs_used
            except RepairBudgetStorageError:
                current_stage = "VALIDATION_INFRASTRUCTURE_ERROR"
                raise
            current_stage = (
                "VALIDATION_REPAIR_LIMIT"
                if exc.reason == "repair_budget_exhausted"
                else "VALIDATION_INFRASTRUCTURE_ERROR"
            )
            raise
        except RepairBudgetCompleted:
            current_stage = "TASK_ALREADY_COMPLETED"
            raise
        except RepairBudgetStorageError:
            current_stage = "VALIDATION_INFRASTRUCTURE_ERROR"
            raise
        repair_count = budget_snapshot.repairs_used
        validation_state = ValidationState()
        validation_runner = ValidationRunner(agent, validation_policy)
        post_edit_runner = ValidationRunner(agent, post_edit_policy)
        validation_round_limit = MAX_VALIDATION_ROUNDS + int(resume)
        if validation_policy.commands and not resume:
            current_stage = "VALIDATOR_PREFLIGHT"
            _diagnostic(
                task_id,
                sandbox_name,
                current_stage,
                "start",
                validation_commands=validation_policy.count,
            )
            preflight_results = await _run_blocking(validation_runner.run)
            validation_state.last_results = tuple(preflight_results)
            failed_preflight = [item for item in preflight_results if not item.passed]
            if failed_preflight:
                validation_state.failures_total += len(failed_preflight)
            infrastructure_failure = next(
                (
                    item
                    for item in failed_preflight
                    if item.failure_kind == "infrastructure_error"
                ),
                None,
            )
            _diagnostic(
                task_id,
                sandbox_name,
                current_stage,
                "error" if infrastructure_failure else "ok",
                test_failures=len(failed_preflight),
                validation_commands=validation_policy.count,
            )
            if infrastructure_failure is not None:
                current_stage = "VALIDATION_INFRASTRUCTURE_ERROR"
                raise RuntimeError(
                    "AGENT_VALIDATION_INFRASTRUCTURE_ERROR: "
                    f"{infrastructure_failure.command} could not run"
                )
            if failed_preflight:
                validation_failure = "\n".join(
                    part
                    for part in (
                        validation_failure,
                        "VALIDATOR_PREFLIGHT_FAILURES:\n"
                        + "\n".join(
                            _protocol_result(item.feedback(validation_round=0))
                            for item in failed_preflight
                        ),
                    )
                    if part
                )
                # Count the first repair, but only after the endpoint is known
                # to be available and before asking the model to repair.
                repair_required_before_model = True
        if resume:
            _diagnostic(
                task_id,
                sandbox_name,
                "RESUME_VALIDATION",
                "start",
                validation_commands=validation_policy.count,
            )

            def report_resume_validation(
                index: int, validation_result: ValidationResult
            ) -> None:
                _diagnostic(
                    task_id,
                    sandbox_name,
                    "RESUME_VALIDATION_COMMAND",
                    "ok" if validation_result.passed else "error",
                    validation_command_index=index,
                    returncode=validation_result.returncode,
                )

            resume_results = await _run_blocking(validation_runner.run,
                on_result=report_resume_validation
            )
            validation_state.start_round(validation_round_limit)
            if validation_state.finish_round(
                resume_results, agent.mutation_generation
            ):
                repair_budget_store.complete_task(task_id)
                _diagnostic(
                    task_id,
                    sandbox_name,
                    "RESUME_VALIDATION",
                    "ok",
                    validation_round=validation_state.validation_rounds,
                    validation_commands=validation_policy.count,
                )
                _diagnostic(
                    task_id,
                    sandbox_name,
                    "DONE",
                    "ok",
                    result_status="validated",
                    validated=True,
                    resumed=True,
                    actions=0,
                    model_calls=0,
                    **token_metrics(),
                    reasoning_chars=0,
                    read_bytes=agent.read_bytes,
                    write_bytes=agent.write_bytes,
                    validation_commands=validation_policy.count,
                    validation_failures=validation_state.failures_total,
                    validation_rounds=validation_state.validation_rounds,
                    repeated_actions=progress_guard.repeated_actions,
                    discovery_actions=progress_guard.discovery_actions,
                    protocol_errors=protocol_errors,
                    rollback_count=agent.rollback_count,
                    elapsed_ms=_elapsed_ms(started),
                )
                model = validate_text(
                    os.environ.get("QWEN_MODEL", DEFAULT_MODEL),
                    field="model",
                    max_bytes=MAX_MODEL_IDENTIFIER_BYTES,
                    max_chars=MAX_MODEL_IDENTIFIER_CHARS,
                    code="MODEL_IDENTIFIER_TOO_LONG",
                )
                return AgentResult(
                    status="validated",
                    actions=0,
                    files_changed=sorted(agent.changed_paths),
                    model_calls=0,
                    completion_tokens=None,
                    reasoning_chars=0,
                    elapsed_ms=_elapsed_ms(started),
                    read_bytes=agent.read_bytes,
                    write_bytes=agent.write_bytes,
                    validated=True,
                    validation_commands=validation_policy.count,
                    validation_failures=validation_state.failures_total,
                    validation_rounds=validation_state.validation_rounds,
                    prompt_tokens=None,
                    total_tokens=None,
                    model=model,
                    repeated_actions=progress_guard.repeated_actions,
                    discovery_actions=progress_guard.discovery_actions,
                    protocol_errors=protocol_errors,
                    rollback_count=agent.rollback_count,
                    file_edit_actions=file_edit_actions,
                    repair_count=repair_count,
                    max_actions=max_actions,
                    action_limit_usage=0.0,
                    host_validation_status="passed",
                    task_id=task_id,
                    last_host_validation=[
                        _validation_result_record(item, cwd=agent.root)
                        for item in validation_state.last_results
                    ],
                )

            failed_resume_result = next(
                item for item in resume_results if not item.passed
            )
            if failed_resume_result.failure_kind == "infrastructure_error":
                current_stage = "VALIDATION_INFRASTRUCTURE_ERROR"
                raise RuntimeError(
                    "AGENT_VALIDATION_INFRASTRUCTURE_ERROR: "
                    f"{failed_resume_result.command} could not run"
                )
            validation_failure = "\n".join(
                part
                for part in (
                    validation_failure,
                    "RESUME_PREFLIGHT_FAILURES:\n"
                    + "\n".join(
                        _protocol_result(result.feedback(validation_round=1))
                        for result in resume_results
                        if not result.passed
                    ),
                )
                if part
            )
            validation_state.prepare_retry()
            repair_required_before_model = True

        conversation = AgentConversation(
            task,
            allow,
            read_only_values,
            allowed_command_values,
            validation_failure,
            validation_policy.display_commands,
            max_actions,
        )
        _diagnostic(
            task_id,
            sandbox_name,
            "PRECHECK",
            "ok",
            validation_commands=validation_policy.count,
        )

        current_stage = "ENDPOINT_CONNECT"
        _diagnostic(task_id, sandbox_name, current_stage, "start")
        base_url = _configured_base_url()
        model = validate_text(
            os.environ.get("QWEN_MODEL", DEFAULT_MODEL),
            field="model",
            max_bytes=MAX_MODEL_IDENTIFIER_BYTES,
            max_chars=MAX_MODEL_IDENTIFIER_CHARS,
            code="MODEL_IDENTIFIER_TOO_LONG",
        )
        async with httpx.AsyncClient(
            timeout=HTTP_TIMEOUT,
            trust_env=False,
            follow_redirects=False,
            headers=_omlx_api_headers(),
        ) as client:
            preflight_attempts = await _preflight(client, base_url, model)
            if repair_required_before_model:
                reserve_code_repair()
            _diagnostic(
                task_id,
                sandbox_name,
                current_stage,
                "ok",
                attempts=preflight_attempts,
            )
            for action_number in range(1, max_actions + 1):
                current_stage = "MODEL_REQUEST"
                writable_paths = [
                    scope for scope, _is_directory in agent.writable_scopes
                ]
                exact_writable_files = (
                    writable_paths
                    if all(
                        not is_directory
                        for _scope, is_directory in agent.writable_scopes
                    )
                    else None
                )
                validation_retry_required = bool(
                    validation_state.repair_required
                    or progress_guard.failure_pending
                )
                baseline_repair_required = bool(
                    validation_failure and agent.mutation_generation == 0
                )
                repair_discovery_limit = (
                    DISCOVERY_ACTIONS_AFTER_FAILED_VALIDATION
                    if validation_retry_required
                    else DISCOVERY_ACTIONS_BEFORE_REQUIRED_EDIT
                )
                require_edit = bool(
                    pending_repair_read_path is not None
                    or (
                        (baseline_repair_required or validation_retry_required)
                        and progress_guard.discovery_actions
                        >= repair_discovery_limit
                    )
                )
                edit_instruction = None
                if require_edit:
                    if exact_writable_files is not None:
                        target_scope_instruction = (
                            "The only writable file paths are: "
                            + ", ".join(sorted(exact_writable_files))
                            + ". Choose the implicated implementation from this list; "
                            "do not target a test or read-only file."
                        )
                    else:
                        target_scope_instruction = (
                            "The writable scopes are: "
                            + ", ".join(sorted(writable_paths))
                            + ". Keep the repair inside those scopes and do not edit "
                            "a test or read-only file."
                        )
                    if pending_repair_read_path is not None:
                        edit_instruction = (
                            "The previous source edit was rejected because the "
                            "target file's current contents do not support that "
                            "edit. The next action must read exactly "
                            f"{pending_repair_read_path} once to refresh the source "
                            "before editing. After reading, choose a unique current "
                            "replacement anchor. Use a targeted replace for an "
                            "existing file unless you have completely read it. Do "
                            "not repeat the rejected edit or inspect another file."
                        )
                    elif validation_retry_required:
                        edit_instruction = (
                            "A compiler or test failure is still unresolved. You "
                            f"have used {progress_guard.discovery_actions} targeted "
                            "discovery actions since that failure. The next action "
                            "must be a small in-scope replace or write to the "
                            "implicated implementation, based on the retained "
                            "diagnostic and verified API declarations. Do not read, "
                            "grep, or finish before making the repair."
                        )
                    else:
                        edit_instruction = (
                            "The supplied baseline validation is failing and you "
                            f"have already used {progress_guard.discovery_actions} "
                            "discovery actions without a code change. The next "
                            "action must be a small in-scope replace or write based "
                            "on the retained file evidence. Do not read, grep, run, "
                            "or finish before making that edit."
                        )
                    edit_instruction = (
                        f"{edit_instruction}\n{target_scope_instruction}"
                    )
                messages, history_stats = conversation.snapshot(required_instruction=edit_instruction)
                model_calls += 1
                _diagnostic(
                    task_id,
                    sandbox_name,
                    current_stage,
                    "start",
                    model_call=model_calls,
                    action_phase="edit_required" if require_edit else "discover_or_edit",
                    **history_stats,
                )
                if require_edit:
                    edit_generation_options: dict[str, Any] = {
                        "require_edit": True, "profile": profile
                    }
                    if exact_writable_files is not None:
                        edit_generation_options["editable_file_paths"] = (
                            exact_writable_files
                        )
                    if pending_repair_read_path is not None:
                        edit_generation_options["repair_read_path"] = (
                            pending_repair_read_path
                        )
                    generation = await _generate_agent_turn(
                        client,
                        base_url,
                        model,
                        messages,
                        **edit_generation_options,
                    )
                else:
                    generation = await _generate_agent_turn(
                        client, base_url, model, messages, profile=profile
                    )
                repair_reservation_pending = False
                _diagnostic(
                    task_id,
                    sandbox_name,
                    current_stage,
                    "ok",
                    model_call=model_calls,
                    elapsed_ms=generation.elapsed_ms,
                )
                prompt_token_counts.append(generation.prompt_tokens)
                completion_token_counts.append(generation.completion_tokens)
                total_token_counts.append(generation.total_tokens)
                reasoning_token_counts.append(generation.reasoning_tokens)
                if first_token_ms is None:
                    first_token_ms = generation.first_token_ms
                response_format_warnings += int(generation.response_format_warning)
                generation_request_attempts += generation.generation_request_attempts
                prefill_memory_retries += generation.prefill_memory_retries
                reasoning_chars += generation.reasoning_chars
                current_stage = "MODEL_RESPONSE"
                _diagnostic(
                    task_id,
                    sandbox_name,
                    current_stage,
                    "ok",
                    model_call=model_calls,
                    prompt_tokens=generation.prompt_tokens,
                    completion_tokens=generation.completion_tokens,
                    total_tokens=generation.total_tokens,
                    finish_reason=generation.finish_reason,
                    response_chars=generation.response_chars,
                    stream_bytes=generation.stream_bytes,
                    event_count=generation.event_count,
                    final_content_bytes=generation.final_content_bytes,
                    reasoning_content_bytes=generation.reasoning_content_bytes,
                    http_status=generation.http_status,
                    response_format_warning=generation.response_format_warning,
                    generation_request_attempts=generation.generation_request_attempts,
                    generation_token_cap=generation.generation_token_cap,
                    prefill_memory_retries=generation.prefill_memory_retries,
                )

                current_stage = "ACTION_PARSE"
                try:
                    try:
                        action = parse_action(generation.text)
                    except AgentError:
                        response_parse_errors += 1
                        raise
                    repair_read_allowed = (
                        pending_repair_read_path is not None
                        and action.get("action") == "read"
                        and action.get("path") == pending_repair_read_path
                    )
                    if pending_repair_read_path is not None and not repair_read_allowed:
                        raise AgentError(
                            "AGENT_REPAIR_SOURCE_REFRESH_REQUIRED: the previous "
                            "source edit was rejected; the next action must read "
                            f"exactly {pending_repair_read_path} before editing"
                        )
                    if (
                        require_edit
                        and action.get("action") not in {"replace", "write"}
                        and not repair_read_allowed
                    ):
                        raise AgentError(
                            "AGENT_REPAIR_EDIT_REQUIRED: the baseline validation "
                            "failed; choose an in-scope replace or write action"
                        )
                except AgentError as exc:
                    _diagnostic(
                        task_id,
                        sandbox_name,
                        current_stage,
                        "error",
                        model_call=model_calls,
                        kind=_error_kind(exc, stage=current_stage),
                        response_chars=len(generation.text),
                    )
                    protocol_errors += 1
                    protocol_error_streak += 1
                    if protocol_error_streak > MAX_PROTOCOL_ERRORS:
                        raise RuntimeError(f"AGENT_PROTOCOL_FAILED: {exc}") from exc
                    result = {"ok": False, "error": str(exc)}
                    result_content = _protocol_result(result)
                    conversation.record(
                        generation.text,
                        None,
                        result,
                        files_read=agent.fully_observed_files,
                        files_changed=agent.changed_paths,
                        actions_completed=action_number,
                        protocol_errors=protocol_errors,
                    )
                    _diagnostic(
                        task_id,
                        sandbox_name,
                        "MODEL_FEEDBACK",
                        "sent",
                        model_call=model_calls,
                        feedback_chars=len(result_content),
                    )
                    continue

                if action.get("action") in {"replace", "write"}:
                    file_edit_actions += 1

                _diagnostic(
                    task_id,
                    sandbox_name,
                    current_stage,
                    "ok",
                    model_call=model_calls,
                    action_type=action.get("action"),
                )
                current_stage = "ACTION_VALIDATE"
                _diagnostic(
                    task_id,
                    sandbox_name,
                    current_stage,
                    "start",
                    model_call=model_calls,
                    action_type=action.get("action"),
                )
                mutation_generation_before = agent.mutation_generation
                if (
                    action.get("action") == "done"
                    and validation_state.repair_required
                ):
                    result = {
                        "ok": False,
                        "action": "done",
                        "error": (
                            "validation_repair_required: a required host check "
                            "failed after the last code state. Make a relevant "
                            "in-scope change before finishing."
                        ),
                    }
                    _diagnostic(
                        task_id,
                        sandbox_name,
                        current_stage,
                        "error",
                        model_call=model_calls,
                        kind="validation_repair_required",
                    )
                elif progress_guard.is_previously_failed_edit(action):
                    result = {
                        "ok": False,
                        "action": action.get("action"),
                        "error": (
                            "AGENT_IDENTICAL_FAILED_EDIT: this exact source edit "
                            "was already applied and its immediate compiler/test "
                            "validation failed. Do not repeat it."
                        ),
                        "repair_directive": (
                            "Do not repeat this edit. Use the retained validation "
                            "diagnostic and last edit summary to change a different "
                            "relevant part of the implementation, then run the "
                            "required validation."
                        ),
                    }
                    _diagnostic(
                        task_id,
                        sandbox_name,
                        current_stage,
                        "error",
                        model_call=model_calls,
                        kind="identical_failed_edit",
                    )
                else:
                    try:
                        result = await _run_blocking(agent.execute, action)
                    except AgentError as exc:
                        _diagnostic(
                            task_id,
                            sandbox_name,
                            current_stage,
                            "error",
                            model_call=model_calls,
                            kind=_error_kind(exc, stage=current_stage),
                        )
                        protocol_errors += 1
                        protocol_error_streak += 1
                        if protocol_error_streak > MAX_PROTOCOL_ERRORS:
                            raise RuntimeError(f"AGENT_ACTION_FAILED: {exc}") from exc
                        result = {"ok": False, "error": str(exc)}
                        error_text = str(exc)
                        replace_content_errors = (
                            error_text.startswith("replace text was not found:")
                            or error_text.startswith(
                                "replace text must match exactly once;"
                            )
                            or error_text.startswith("replace count ")
                        )
                        write_content_errors = (
                            error_text.startswith("read existing file before rewriting:")
                            or error_text.startswith("file changed since it was read:")
                        )
                        edit_type = action.get("action")
                        if (
                            (edit_type == "replace" and replace_content_errors)
                            or (edit_type == "write" and write_content_errors)
                        ) and isinstance(action.get("path"), str):
                            try:
                                repair_path, _ = agent._resolve(
                                    action["path"], readable=True, must_exist=True
                                )
                            except AgentError:
                                repair_path = None
                            if repair_path is not None:
                                pending_repair_read_path = repair_path
                                progress_guard.allow_new_evidence()
                                result["repair_directive"] = (
                                    "Read the current contents at this exact path "
                                    "before choosing a new edit. Do not repeat the "
                                    "rejected edit."
                                )
                        if (
                            require_edit
                            and action.get("action") in {"replace", "write"}
                        ):
                            if exact_writable_files is not None:
                                valid_targets = ", ".join(
                                    sorted(exact_writable_files)
                                )
                                target_guidance = (
                                    "Choose one of these exact writable file paths: "
                                    f"{valid_targets}."
                                )
                            else:
                                target_guidance = (
                                    "Choose a path inside these writable scopes: "
                                    + ", ".join(sorted(writable_paths))
                                    + "."
                                )
                            result["repair_directive"] = (
                                "The attempted edit was rejected and changed no file. "
                                f"{target_guidance} Do not repeat the rejected path or "
                                "edit a test or read-only dependency."
                            )
                    else:
                        if (
                            action.get("action") == "run"
                            and isinstance(action.get("command"), str)
                            and _parse_command(action["command"])
                            in validation_policy.commands
                            and result.get("ok") is not True
                        ):
                            raw_returncode = result.get("returncode")
                            raw_stdout = result.get("stdout", "")
                            raw_stderr = result.get("stderr", "")
                            validation_result = ValidationResult(
                                shlex.join(_parse_command(action["command"])),
                                raw_returncode
                                if isinstance(raw_returncode, int)
                                and not isinstance(raw_returncode, bool)
                                else 1,
                                raw_stdout if isinstance(raw_stdout, str) else "",
                                raw_stderr if isinstance(raw_stderr, str) else "",
                            )
                            validation_state.last_results = (validation_result,)
                            validation_state.failures_total += 1
                            validation_state.phase = ValidationPhase.FAILED
                            validation_state.validated_generation = None
                            validation_state.repair_required = True
                            if validation_result.failure_kind == "infrastructure_error":
                                current_stage = "VALIDATION_INFRASTRUCTURE_ERROR"
                                raise RuntimeError(
                                    "AGENT_VALIDATION_INFRASTRUCTURE_ERROR: "
                                    f"{validation_result.command} could not run"
                                )
                            reserve_code_repair()
                            result["validation_failure_kind"] = "test_failure"
                            result["repair_directive"] = (
                                "The allowlisted validation command ran and reported "
                                "a test or compiler failure. Inspect its output and "
                                "make one targeted in-scope code repair."
                            )
                        protocol_error_streak = 0
                        _diagnostic(
                            task_id,
                            sandbox_name,
                            current_stage,
                            "ok",
                            model_call=model_calls,
                            action_type=action.get("action"),
                        )

                if (
                    pending_repair_read_path is not None
                    and action.get("action") == "read"
                    and action.get("path") == pending_repair_read_path
                    and result.get("ok") is True
                ):
                    pending_repair_read_path = None

                mutation_occurred = (
                    agent.mutation_generation != mutation_generation_before
                )
                if mutation_occurred:
                    validation_state.mark_mutation(agent.mutation_generation)
                    if post_edit_policy.commands:
                        post_edit_validation_runs += 1

                        def report_post_edit_validation(
                            index: int, validation_result: ValidationResult
                        ) -> None:
                            _diagnostic(
                                task_id,
                                sandbox_name,
                                "POST_EDIT_VALIDATION_COMMAND",
                                "ok" if validation_result.passed else "error",
                                model_call=model_calls,
                                validation_command_index=index,
                                returncode=validation_result.returncode,
                                mutation_generation=agent.mutation_generation,
                            )

                        post_edit_results = await _run_blocking(post_edit_runner.run,
                            on_result=report_post_edit_validation
                        )
                        post_edit_passed = validation_state.finish_post_edit_check(
                            post_edit_results,
                            agent.mutation_generation,
                        )
                        failed_post_edit_result = next(
                            (
                                validation_result
                                for validation_result in post_edit_results
                                if not validation_result.passed
                            ),
                            None,
                        )
                        if post_edit_passed and failed_post_edit_result is None:
                            result["post_edit_validation"] = {
                                "ok": True,
                                "action": "post_edit_validation",
                                "commands": [
                                    validation_result.command
                                    for validation_result in post_edit_results
                                ],
                                "mutation_generation": agent.mutation_generation,
                            }
                            _diagnostic(
                                task_id,
                                sandbox_name,
                                "POST_EDIT_VALIDATION",
                                "ok",
                                model_call=model_calls,
                                validation_commands=len(post_edit_results),
                                mutation_generation=agent.mutation_generation,
                            )
                        else:
                            if failed_post_edit_result is None:
                                raise RuntimeError(
                                    "post-edit validation returned no results"
                                )
                            post_edit_validation_failures += 1
                            if (
                                failed_post_edit_result.failure_kind
                                == "infrastructure_error"
                            ):
                                current_stage = "VALIDATION_INFRASTRUCTURE_ERROR"
                                raise RuntimeError(
                                    "AGENT_VALIDATION_INFRASTRUCTURE_ERROR: "
                                    f"{failed_post_edit_result.command} could not run"
                                )
                            reserve_code_repair()
                            failure_feedback = failed_post_edit_result.feedback(
                                validation_round=post_edit_validation_runs
                            )
                            failure_feedback["action"] = "post_edit_validation"
                            failure_feedback["repair_directive"] = (
                                "Inspect this exact compiler or test failure, return "
                                "to the implicated in-scope implementation or test "
                                "dependency, verify its declared API, and make a "
                                "targeted repair before rerunning validation."
                            )
                            result["post_edit_validation"] = failure_feedback
                            _diagnostic(
                                task_id,
                                sandbox_name,
                                "POST_EDIT_VALIDATION",
                                "error",
                                model_call=model_calls,
                                validation_commands=len(post_edit_results),
                                returncode=failed_post_edit_result.returncode,
                                mutation_generation=agent.mutation_generation,
                            )
                repeat_count = progress_guard.observe(
                    action,
                    result,
                    mutation_occurred=mutation_occurred,
                )
                if repeat_count > 1:
                    result["progress_warning"] = (
                        "This identical action returned the same result before. "
                        "Reuse the retained result and choose different evidence, "
                        "make a code change, or run a corrective test."
                    )
                    _diagnostic(
                        task_id,
                        sandbox_name,
                        "ACTION_PROGRESS",
                        "warning",
                        model_call=model_calls,
                        action_type=action.get("action"),
                        repeat_count=repeat_count,
                        repeated_actions=progress_guard.repeated_actions,
                        discovery_actions=progress_guard.discovery_actions,
                    )
                if progress_guard.discovery_actions == DISCOVERY_PROGRESS_WARNING_AT:
                    warning = (
                        f"You have used {progress_guard.discovery_actions} "
                        "read/grep or failed run actions without a code change "
                        "or passing command. Stop broad discovery and use the "
                        "next actions for the smallest relevant edit and check."
                    )
                    previous_warning = result.get("progress_warning")
                    result["progress_warning"] = (
                        f"{previous_warning} {warning}"
                        if isinstance(previous_warning, str)
                        else warning
                    )
                    _diagnostic(
                        task_id,
                        sandbox_name,
                        "ACTION_PROGRESS",
                        "warning",
                        model_call=model_calls,
                        kind="discovery_budget",
                        discovery_actions=progress_guard.discovery_actions,
                    )
                if (
                    action.get("action") == "done"
                    and validation_state.repair_required
                    and repeat_count >= 2
                ):
                    raise RuntimeError(
                        "AGENT_DONE_WITHOUT_REPAIR: model repeated done after "
                        "required host validation failed"
                    )

                current_stage = "ACTION_EXECUTE"
                _diagnostic(
                    task_id,
                    sandbox_name,
                    current_stage,
                    "ok" if result.get("ok") is True else "error",
                    model_call=model_calls,
                    action_type=result.get("action", action.get("action")),
                    **_action_trace_metadata(action, result),
                    read_bytes=agent.read_bytes,
                    write_bytes=agent.write_bytes,
                    mutation_generation=agent.mutation_generation,
                )
                if result.get("action") == "done" and result.get("ok") is True:
                    validation_state.mark_model_done()
                    current_stage = "MODEL_DONE"
                    _diagnostic(
                        task_id,
                        sandbox_name,
                        current_stage,
                        "ok",
                        actions=action_number,
                        model_calls=model_calls,
                    )
                    if not validation_policy.commands:
                        _diagnostic(
                            task_id,
                            sandbox_name,
                            "DONE",
                            "ok",
                            result_status="done",
                            validated=False,
                            actions=action_number,
                            model_calls=model_calls,
                            **token_metrics(),
                            reasoning_chars=reasoning_chars,
                            read_bytes=agent.read_bytes,
                            write_bytes=agent.write_bytes,
                            validation_commands=0,
                            validation_rounds=0,
                            repeated_actions=progress_guard.repeated_actions,
                            discovery_actions=progress_guard.discovery_actions,
                            protocol_errors=protocol_errors,
                            post_edit_validation_runs=post_edit_validation_runs,
                            post_edit_validation_failures=post_edit_validation_failures,
                            rollback_count=agent.rollback_count,
                            elapsed_ms=_elapsed_ms(started),
                        )
                        return AgentResult(
                            status="done",
                            actions=action_number,
                            files_changed=sorted(agent.changed_paths),
                            model_calls=model_calls,
                            reasoning_chars=reasoning_chars,
                            elapsed_ms=_elapsed_ms(started),
                            read_bytes=agent.read_bytes,
                            write_bytes=agent.write_bytes,
                            validated=False,
                            validation_commands=0,
                            validation_failures=0,
                            validation_rounds=0,
                            **token_metrics(),
                            model=model,
                            repeated_actions=progress_guard.repeated_actions,
                            discovery_actions=progress_guard.discovery_actions,
                            protocol_errors=protocol_errors,
                            post_edit_validation_runs=post_edit_validation_runs,
                            post_edit_validation_failures=post_edit_validation_failures,
                            rollback_count=agent.rollback_count,
                            file_edit_actions=file_edit_actions,
                            repair_count=repair_count,
                            max_actions=max_actions,
                            action_limit_usage=action_number / max_actions,
                            host_validation_status="not_configured",
                            task_id=task_id,
                        )

                    current_stage = "VALIDATION_START"
                    validation_round = validation_state.start_round(
                        validation_round_limit
                    )
                    _diagnostic(
                        task_id,
                        sandbox_name,
                        current_stage,
                        "start",
                        validation_round=validation_round,
                        validation_commands=validation_policy.count,
                    )

                    def report_validation_command(
                        index: int, validation_result: ValidationResult
                    ) -> None:
                        _diagnostic(
                            task_id,
                            sandbox_name,
                            "VALIDATION_COMMAND",
                            "ok" if validation_result.passed else "error",
                            validation_round=validation_round,
                            validation_command_index=index,
                            returncode=validation_result.returncode,
                        )

                    validation_results = await _run_blocking(validation_runner.run,
                        on_result=report_validation_command
                    )
                    if validation_state.finish_round(
                        validation_results, agent.mutation_generation
                    ):
                        repair_budget_store.complete_task(task_id)
                        _diagnostic(
                            task_id,
                            sandbox_name,
                            "VALIDATION_PASSED",
                            "ok",
                            validation_round=validation_round,
                            validation_commands=validation_policy.count,
                        )
                        _diagnostic(
                            task_id,
                            sandbox_name,
                            "DONE",
                            "ok",
                            result_status="validated",
                            validated=True,
                            actions=action_number,
                            model_calls=model_calls,
                            **token_metrics(),
                            reasoning_chars=reasoning_chars,
                            read_bytes=agent.read_bytes,
                            write_bytes=agent.write_bytes,
                            validation_commands=validation_policy.count,
                            validation_failures=validation_state.failures_total,
                            validation_rounds=validation_state.validation_rounds,
                            repeated_actions=progress_guard.repeated_actions,
                            discovery_actions=progress_guard.discovery_actions,
                            protocol_errors=protocol_errors,
                            post_edit_validation_runs=post_edit_validation_runs,
                            post_edit_validation_failures=post_edit_validation_failures,
                            rollback_count=agent.rollback_count,
                            elapsed_ms=_elapsed_ms(started),
                        )
                        return AgentResult(
                            status="validated",
                            actions=action_number,
                            files_changed=sorted(agent.changed_paths),
                            model_calls=model_calls,
                            reasoning_chars=reasoning_chars,
                            elapsed_ms=_elapsed_ms(started),
                            read_bytes=agent.read_bytes,
                            write_bytes=agent.write_bytes,
                            validated=True,
                            validation_commands=validation_policy.count,
                            validation_failures=validation_state.failures_total,
                            validation_rounds=validation_state.validation_rounds,
                            **token_metrics(),
                            model=model,
                            repeated_actions=progress_guard.repeated_actions,
                            discovery_actions=progress_guard.discovery_actions,
                            protocol_errors=protocol_errors,
                            post_edit_validation_runs=post_edit_validation_runs,
                            post_edit_validation_failures=post_edit_validation_failures,
                            rollback_count=agent.rollback_count,
                            file_edit_actions=file_edit_actions,
                            repair_count=repair_count,
                            max_actions=max_actions,
                            action_limit_usage=action_number / max_actions,
                            host_validation_status="passed",
                            task_id=task_id,
                            last_host_validation=[
                                _validation_result_record(item, cwd=agent.root)
                                for item in validation_state.last_results
                            ],
                        )

                    failed_result = next(
                        validation_result
                        for validation_result in validation_results
                        if not validation_result.passed
                    )
                    current_stage = "VALIDATION_FAILED"
                    _diagnostic(
                        task_id,
                        sandbox_name,
                        current_stage,
                        "error",
                        validation_round=validation_round,
                        validation_command_index=validation_results.index(
                            failed_result
                        )
                        + 1,
                        returncode=failed_result.returncode,
                        failure_kind=failed_result.failure_kind,
                    )
                    if failed_result.failure_kind == "infrastructure_error":
                        current_stage = "VALIDATION_INFRASTRUCTURE_ERROR"
                        raise RuntimeError(
                            "AGENT_VALIDATION_INFRASTRUCTURE_ERROR: "
                            f"{failed_result.command} could not run"
                        )
                    reserve_code_repair()
                    if validation_state.validation_rounds >= validation_round_limit:
                        raise RuntimeError(
                            f"AGENT_VALIDATION_LIMIT: {validation_round_limit}"
                        )
                    feedback = failed_result.feedback(validation_round)
                    if repeat_count > 1:
                        feedback["progress_warning"] = result["progress_warning"]
                    conversation.record(
                        generation.text,
                        {"action": "validation"},
                        feedback,
                        files_read=agent.fully_observed_files,
                        files_changed=agent.changed_paths,
                        actions_completed=action_number,
                        protocol_errors=protocol_errors,
                    )
                    validation_state.prepare_retry()
                    _diagnostic(
                        task_id,
                        sandbox_name,
                        "MODEL_FEEDBACK",
                        "sent",
                        model_call=model_calls,
                        feedback_chars=len(_protocol_result(feedback)),
                    )
                    continue
                result_content = _protocol_result(result)
                conversation.record(
                    generation.text,
                    action,
                    result,
                    files_read=agent.fully_observed_files,
                    files_changed=agent.changed_paths,
                    actions_completed=action_number,
                    protocol_errors=protocol_errors,
                )
                _diagnostic(
                    task_id,
                    sandbox_name,
                    "MODEL_FEEDBACK",
                    "sent",
                    model_call=model_calls,
                    feedback_chars=len(result_content),
                )
        raise RuntimeError(f"AGENT_ACTION_LIMIT: {max_actions}")
    except Exception as exc:
        failed_generation_token_cap: int | None = None
        if isinstance(exc, RuntimeError):
            generation_failure = re.search(
                r"\battempts=(\d+) generation_token_cap=(\d+) "
                r"prefill_memory_retries=(\d+)",
                str(exc),
            )
            if generation_failure is not None:
                generation_request_attempts += int(generation_failure.group(1))
                failed_generation_token_cap = int(generation_failure.group(2))
                prefill_memory_retries += int(generation_failure.group(3))
        kind = _error_kind(exc, stage=current_stage)
        agent_infrastructure_failure = _is_agent_infrastructure_error(
            kind, current_stage
        )
        if repair_reservation_pending:
            try:
                repair_count = repair_budget_store.release_repair(task_id)
                repair_reservation_pending = False
            except RepairBudgetError:
                kind = "repair_budget_infrastructure_error"
                agent_infrastructure_failure = False
        if kind == "validation_infrastructure_error":
            try:
                repair_budget_store.block_task(
                    task_id, "validation_infrastructure_error"
                )
            except RepairBudgetStorageError:
                kind = "repair_budget_infrastructure_error"
        elif agent_infrastructure_failure:
            try:
                repair_budget_store.block_task(
                    task_id, "agent_infrastructure_error"
                )
            except RepairBudgetStorageError:
                kind = "repair_budget_infrastructure_error"
        _diagnostic(
            task_id,
            sandbox_name,
            current_stage,
            "error",
            kind=kind,
        )
        _diagnostic(
            task_id,
            sandbox_name,
            "DONE",
            "error",
            failed_stage=current_stage,
            kind=kind,
            model_calls=model_calls,
            **token_metrics(),
            generation_token_cap=failed_generation_token_cap,
            reasoning_chars=reasoning_chars,
            read_bytes=agent.read_bytes if agent is not None else 0,
            write_bytes=agent.write_bytes if agent is not None else 0,
            repeated_actions=progress_guard.repeated_actions,
            discovery_actions=progress_guard.discovery_actions,
            protocol_errors=protocol_errors,
            post_edit_validation_runs=post_edit_validation_runs,
            post_edit_validation_failures=post_edit_validation_failures,
            rollback_count=agent.rollback_count if agent is not None else 0,
            elapsed_ms=_elapsed_ms(started),
        )
        if agent is None or current_stage == "PRECHECK":
            raise

        failure_status = (
            "action_limit"
            if kind == "action_limit"
            else "infrastructure_error"
            if kind
            in {
                "agent_infrastructure_error",
                "validation_infrastructure_error",
                "repair_budget_infrastructure_error",
            }
            or agent_infrastructure_failure
            else "host_validation_failed"
            if kind
            in {
                "done_without_repair",
                "validation_limit",
                "validation_repair_limit",
            }
            else "failed"
        )
        validation_results = (
            validation_state.last_results
            if validation_state is not None and validation_state.last_results
            else ()
        )
        if kind in {
            "validation_infrastructure_error",
            "repair_budget_infrastructure_error",
        }:
            host_validation_status = "infrastructure_error"
        elif validation_policy is None or not validation_policy.commands:
            host_validation_status = "not_configured"
        elif not validation_results:
            host_validation_status = "not_run"
        elif all(result.passed for result in validation_results):
            host_validation_status = "passed"
        elif any(
            result.failure_kind == "infrastructure_error"
            for result in validation_results
        ):
            host_validation_status = "infrastructure_error"
        else:
            host_validation_status = "failed"

        failure_reason = {
            "action_limit": "Configured action budget was exhausted before completion.",
            "done_without_repair": (
                "Required host validation failed and the model repeated done "
                "without repairing the sandbox."
            ),
            "validation_limit": (
                "Required host validation did not pass within the allowed rounds."
            ),
            "validation_infrastructure_error": (
                "Host validation could not run in the configured command sandbox; "
                "the worker stopped without requesting a code repair."
            ),
            "agent_infrastructure_error": (
                "The Qwen endpoint was unavailable; the task was blocked without "
                "consuming a code repair."
            ),
            "endpoint_unreachable": (
                "The Qwen endpoint was unavailable; the task was blocked without "
                "consuming a code repair."
            ),
            "timeout": (
                "The Qwen endpoint timed out; the task was blocked without "
                "consuming a code repair."
            ),
            "http_error": (
                "The Qwen endpoint returned an HTTP error; the task was blocked "
                "without consuming a code repair."
            ),
            "repair_budget_infrastructure_error": (
                "The host could not securely read or update the persistent repair "
                "budget; the worker stopped without requesting a code repair."
            ),
            "task_already_completed": (
                "This host-issued sandbox task was already completed."
            ),
            "task_identity_mismatch": (
                "The continuation ID does not match this host-issued sandbox task."
            ),
            "validation_repair_limit": (
                "Required host validation still fails after the maximum of three "
                "reasoned code repair rounds."
            ),
        }.get(kind, f"Agent execution failed during {current_stage}.")
        if isinstance(exc, AgentGenerationHTTPError):
            failure_reason += exc.memory_hint
        elapsed_ms = _elapsed_ms(started)
        failure_result = AgentResult(
            status=failure_status,
            actions=model_calls,
            files_changed=sorted(agent.changed_paths),
            model_calls=model_calls,
            reasoning_chars=reasoning_chars,
            elapsed_ms=elapsed_ms,
            read_bytes=agent.read_bytes,
            write_bytes=agent.write_bytes,
            validated=False,
            validation_commands=(validation_policy.count if validation_policy else 0),
            validation_failures=(
                validation_state.failures_total if validation_state else 0
            ),
            validation_rounds=(
                validation_state.validation_rounds if validation_state else 0
            ),
            **token_metrics(),
            model=model,
            repeated_actions=progress_guard.repeated_actions,
            discovery_actions=progress_guard.discovery_actions,
            protocol_errors=protocol_errors,
            post_edit_validation_runs=post_edit_validation_runs,
            post_edit_validation_failures=post_edit_validation_failures,
            rollback_count=agent.rollback_count,
            file_edit_actions=file_edit_actions,
            repair_count=repair_count,
            max_actions=max_actions if isinstance(max_actions, int) else None,
            action_limit_usage=(
                min(model_calls / max_actions, 1.0)
                if isinstance(max_actions, int) and max_actions > 0
                else None
            ),
            failure_kind=kind,
            failure_reason=failure_reason,
            host_validation_status=host_validation_status,
            task_id=task_id,
            last_host_validation=(
                [
                    _validation_result_record(result, cwd=agent.root)
                    for result in validation_results
                ]
                if validation_results
                else None
            ),
        )
        _diagnostic(
            task_id,
            sandbox_name,
            "RESULT",
            "failed",
            result_status=failure_status,
            validated=False,
            host_validation_status=host_validation_status,
            max_actions=max_actions,
            action_limit_usage=failure_result.action_limit_usage,
            file_edit_actions=file_edit_actions,
            repair_count=repair_count,
        )
        raise AgentExecutionFailure(str(exc), failure_result) from exc
