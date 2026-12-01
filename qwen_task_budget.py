"""Persistent host-owned repair budgets for logical Qwen tasks."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import stat
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

MAX_VALIDATION_REPAIR_ROUNDS = 3
_TASK_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_BLOCK_REASONS = {
    "agent_infrastructure_error",
    "repair_budget_exhausted",
    "validation_infrastructure_error",
    "repair_budget_infrastructure_error",
}


class RepairBudgetError(RuntimeError):
    """Base error for a task whose repair budget cannot be used."""


class RepairBudgetBlocked(RepairBudgetError):
    """The host has permanently blocked this task ID."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class RepairBudgetExhausted(RepairBudgetBlocked):
    """The task has already used all permitted code repairs."""

    def __init__(self, _reason: str = "repair_budget_exhausted") -> None:
        self.reason = "repair_budget_exhausted"
        RepairBudgetError.__init__(
            self,
            f"AGENT_VALIDATION_REPAIR_LIMIT: {MAX_VALIDATION_REPAIR_ROUNDS}",
        )


class RepairBudgetCompleted(RepairBudgetError):
    """The task ID already completed and cannot be reopened."""


class RepairBudgetIdentityError(RepairBudgetError):
    """A continuation ID does not match its host-bound sandbox identity."""


class RepairBudgetStorageError(RepairBudgetError):
    """The secure host-side repair record could not be read or written."""


@dataclass(frozen=True)
class RepairBudgetSnapshot:
    task_id: str
    repairs_used: int
    blocked_reason: str | None
    completed: bool


def new_task_id() -> str:
    """Create an opaque ID in the host process, outside the model protocol."""
    return uuid.uuid4().hex


def validate_task_id(task_id: str | None) -> str:
    """Validate a host-provided continuation ID or allocate a new one."""
    if task_id is None:
        return new_task_id()
    if not isinstance(task_id, str) or _TASK_ID_PATTERN.fullmatch(task_id) is None:
        raise ValueError("task_id must be a host-issued 32-character lowercase hex ID")
    return task_id


def default_repair_budget_path() -> Path:
    if sys.platform == "darwin":
        state_root = Path.home() / "Library" / "Application Support"
    elif os.name == "nt":
        state_root = Path(
            os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")
        )
    else:
        state_root = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
    return state_root / "qwen-codex-worker" / "repair-budgets.sqlite3"


def _assert_private_state(path: Path, *, directory: bool) -> None:
    try:
        metadata = path.lstat()
    except OSError:
        raise RepairBudgetStorageError from None
    expected_type = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected_type(metadata.st_mode):
        raise RepairBudgetStorageError("repair budget state has an unexpected file type")
    if os.name != "nt" and stat.S_IMODE(metadata.st_mode) & 0o077:
        raise RepairBudgetStorageError("repair budget state is not private")
    if hasattr(os, "getuid") and metadata.st_uid != os.getuid():
        raise RepairBudgetStorageError("repair budget state has an unexpected owner")


class RepairBudgetStore:
    """Atomic, owner-only SQLite record that model sandboxes cannot write."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_repair_budget_path()

    def _connect(self) -> sqlite3.Connection:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            _assert_private_state(self.path.parent, directory=True)
            flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            try:
                descriptor = os.open(self.path, flags, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(descriptor)
            _assert_private_state(self.path, directory=False)
            connection = sqlite3.connect(
                str(self.path), timeout=5.0, isolation_level=None
            )
            connection.execute("PRAGMA busy_timeout = 5000")
            connection.execute("PRAGMA synchronous = FULL")
            return connection
        except RepairBudgetStorageError:
            raise
        except (OSError, sqlite3.Error):
            raise RepairBudgetStorageError(
                "secure repair budget storage is unavailable"
            ) from None

    @staticmethod
    def _ensure_table(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS task_repair_budgets ("
            "task_id TEXT PRIMARY KEY, "
            "repairs_used INTEGER NOT NULL CHECK (repairs_used BETWEEN 0 AND 3), "
            "blocked_reason TEXT, "
            "completed INTEGER NOT NULL CHECK (completed IN (0, 1))"
            ")"
        )

    @staticmethod
    def _snapshot(row: tuple[object, ...]) -> RepairBudgetSnapshot:
        task_id, repairs_used, blocked_reason, completed = row
        if (
            not isinstance(task_id, str)
            or _TASK_ID_PATTERN.fullmatch(task_id) is None
            or isinstance(repairs_used, bool)
            or not isinstance(repairs_used, int)
            or not 0 <= repairs_used <= MAX_VALIDATION_REPAIR_ROUNDS
            or (blocked_reason is not None and blocked_reason not in _BLOCK_REASONS)
            or completed not in (0, 1)
        ):
            raise RepairBudgetStorageError("repair budget record is invalid")
        return RepairBudgetSnapshot(
            task_id=task_id,
            repairs_used=repairs_used,
            blocked_reason=blocked_reason,
            completed=bool(completed),
        )

    def _begin(self, connection: sqlite3.Connection, task_id: str) -> None:
        self._ensure_table(connection)
        connection.execute(
            "INSERT OR IGNORE INTO task_repair_budgets "
            "(task_id, repairs_used, blocked_reason, completed) VALUES (?, 0, NULL, 0)",
            (task_id,),
        )

    @staticmethod
    def _sandbox_key(sandbox: str | Path) -> str:
        try:
            root = Path(sandbox).expanduser().resolve(strict=True)
            metadata = root.stat()
        except (OSError, RuntimeError, ValueError):
            raise RepairBudgetStorageError(
                "sandbox task identity could not be verified"
            ) from None
        if not root.is_dir():
            raise RepairBudgetStorageError(
                "sandbox task identity could not be verified"
            )
        birth_time = getattr(metadata, "st_birthtime_ns", None)
        if birth_time is None:
            st_birthtime = getattr(metadata, "st_birthtime", None)
            if st_birthtime is not None:
                birth_time = int(st_birthtime * 1_000_000_000)
        identity = (
            f"{metadata.st_dev}:{metadata.st_ino}:{birth_time}"
            if metadata.st_ino and birth_time is not None
            else str(root)
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def assign_task_id(
        self, sandbox: str | Path, requested_task_id: str | None = None
    ) -> str:
        """Return the host-issued ID bound to this sandbox, creating it once."""
        if requested_task_id is not None:
            requested_task_id = validate_task_id(requested_task_id)
        sandbox_key = self._sandbox_key(sandbox)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS sandbox_task_bindings ("
                "sandbox_key TEXT PRIMARY KEY, "
                "task_id TEXT NOT NULL UNIQUE)"
            )
            row = connection.execute(
                "SELECT task_id FROM sandbox_task_bindings WHERE sandbox_key = ?",
                (sandbox_key,),
            ).fetchone()
            if row is not None:
                assigned = row[0]
                if (
                    not isinstance(assigned, str)
                    or _TASK_ID_PATTERN.fullmatch(assigned) is None
                ):
                    raise RepairBudgetStorageError(
                        "sandbox task identity record is invalid"
                    )
                if requested_task_id is not None and requested_task_id != assigned:
                    raise RepairBudgetIdentityError(
                        "task_id does not match the host-issued sandbox identity"
                    )
                connection.commit()
                return assigned
            if requested_task_id is not None:
                raise RepairBudgetIdentityError(
                    "task_id is not a host-issued ID for this sandbox"
                )
            assigned = new_task_id()
            connection.execute(
                "INSERT INTO sandbox_task_bindings (sandbox_key, task_id) "
                "VALUES (?, ?)",
                (sandbox_key, assigned),
            )
            connection.commit()
            return assigned
        except RepairBudgetError:
            if connection.in_transaction:
                connection.rollback()
            raise
        except sqlite3.Error:
            if connection.in_transaction:
                connection.rollback()
            raise RepairBudgetStorageError(
                "secure repair budget storage is unavailable"
            ) from None
        finally:
            connection.close()

    def _read_snapshot(
        self, connection: sqlite3.Connection, task_id: str
    ) -> RepairBudgetSnapshot:
        row = connection.execute(
            "SELECT task_id, repairs_used, blocked_reason, completed "
            "FROM task_repair_budgets WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        if row is None:
            raise RepairBudgetStorageError("repair budget record is missing")
        return self._snapshot(row)

    def start_task(
        self, task_id: str, *, allow_exhausted_resume: bool = False
    ) -> RepairBudgetSnapshot:
        task_id = validate_task_id(task_id)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._begin(connection, task_id)
            snapshot = self._read_snapshot(connection, task_id)
            if snapshot.blocked_reason is not None:
                if snapshot.blocked_reason == "repair_budget_exhausted":
                    raise RepairBudgetExhausted()
                raise RepairBudgetBlocked(snapshot.blocked_reason)
            if snapshot.completed:
                raise RepairBudgetCompleted("task is already complete")
            if (
                snapshot.repairs_used >= MAX_VALIDATION_REPAIR_ROUNDS
                and not allow_exhausted_resume
            ):
                connection.execute(
                    "UPDATE task_repair_budgets SET blocked_reason = ? WHERE task_id = ?",
                    ("repair_budget_exhausted", task_id),
                )
                connection.commit()
                raise RepairBudgetExhausted("repair_budget_exhausted")
            connection.commit()
            return snapshot
        except RepairBudgetError:
            if connection.in_transaction:
                connection.rollback()
            raise
        except sqlite3.Error:
            if connection.in_transaction:
                connection.rollback()
            raise RepairBudgetStorageError(
                "secure repair budget storage is unavailable"
            ) from None
        finally:
            connection.close()

    def reserve_repair(self, task_id: str) -> int:
        task_id = validate_task_id(task_id)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._begin(connection, task_id)
            snapshot = self._read_snapshot(connection, task_id)
            if snapshot.blocked_reason is not None:
                if snapshot.blocked_reason == "repair_budget_exhausted":
                    raise RepairBudgetExhausted()
                raise RepairBudgetBlocked(snapshot.blocked_reason)
            if snapshot.completed:
                raise RepairBudgetCompleted("task is already complete")
            if snapshot.repairs_used >= MAX_VALIDATION_REPAIR_ROUNDS:
                connection.execute(
                    "UPDATE task_repair_budgets SET blocked_reason = ? WHERE task_id = ?",
                    ("repair_budget_exhausted", task_id),
                )
                connection.commit()
                raise RepairBudgetExhausted("repair_budget_exhausted")
            repairs_used = snapshot.repairs_used + 1
            connection.execute(
                "UPDATE task_repair_budgets SET repairs_used = ? WHERE task_id = ?",
                (repairs_used, task_id),
            )
            connection.commit()
            return repairs_used
        except RepairBudgetError:
            if connection.in_transaction:
                connection.rollback()
            raise
        except sqlite3.Error:
            if connection.in_transaction:
                connection.rollback()
            raise RepairBudgetStorageError(
                "secure repair budget storage is unavailable"
            ) from None
        finally:
            connection.close()

    def release_repair(self, task_id: str) -> int:
        """Refund an unused reservation when no repair response was produced."""
        task_id = validate_task_id(task_id)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._begin(connection, task_id)
            snapshot = self._read_snapshot(connection, task_id)
            if snapshot.completed:
                raise RepairBudgetCompleted("task is already complete")
            if snapshot.repairs_used < 1:
                raise RepairBudgetStorageError(
                    "repair budget has no reservation to release"
                )
            repairs_used = snapshot.repairs_used - 1
            connection.execute(
                "UPDATE task_repair_budgets SET repairs_used = ? WHERE task_id = ?",
                (repairs_used, task_id),
            )
            connection.commit()
            return repairs_used
        except RepairBudgetError:
            if connection.in_transaction:
                connection.rollback()
            raise
        except sqlite3.Error:
            if connection.in_transaction:
                connection.rollback()
            raise RepairBudgetStorageError(
                "secure repair budget storage is unavailable"
            ) from None
        finally:
            connection.close()

    def block_task(self, task_id: str, reason: str) -> None:
        task_id = validate_task_id(task_id)
        if reason not in _BLOCK_REASONS:
            raise ValueError("unsupported repair budget block reason")
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._begin(connection, task_id)
            connection.execute(
                "UPDATE task_repair_budgets SET blocked_reason = "
                "COALESCE(blocked_reason, ?) WHERE task_id = ?",
                (reason, task_id),
            )
            connection.commit()
        except sqlite3.Error:
            if connection.in_transaction:
                connection.rollback()
            raise RepairBudgetStorageError(
                "secure repair budget storage is unavailable"
            ) from None
        finally:
            connection.close()

    def complete_task(self, task_id: str) -> None:
        task_id = validate_task_id(task_id)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._begin(connection, task_id)
            snapshot = self._read_snapshot(connection, task_id)
            if snapshot.blocked_reason is not None:
                raise RepairBudgetBlocked(snapshot.blocked_reason)
            connection.execute(
                "UPDATE task_repair_budgets SET completed = 1 WHERE task_id = ?",
                (task_id,),
            )
            connection.commit()
        except RepairBudgetError:
            if connection.in_transaction:
                connection.rollback()
            raise
        except sqlite3.Error:
            if connection.in_transaction:
                connection.rollback()
            raise RepairBudgetStorageError(
                "secure repair budget storage is unavailable"
            ) from None
        finally:
            connection.close()

    def snapshot(self, task_id: str) -> RepairBudgetSnapshot:
        task_id = validate_task_id(task_id)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._begin(connection, task_id)
            snapshot = self._read_snapshot(connection, task_id)
            connection.commit()
            return snapshot
        except RepairBudgetError:
            if connection.in_transaction:
                connection.rollback()
            raise
        except sqlite3.Error:
            if connection.in_transaction:
                connection.rollback()
            raise RepairBudgetStorageError(
                "secure repair budget storage is unavailable"
            ) from None
        finally:
            connection.close()
