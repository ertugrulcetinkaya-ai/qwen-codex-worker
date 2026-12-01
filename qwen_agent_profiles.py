"""Bounded profile adapter for qwen_agent.run_qwen_agent.

Exposes two canonical sampling profiles (non-thinking / thinking) and a thin
async wrapper that applies the active profile to every agent completion while
preserving all other request fields. Reasoning content is never fed into the
action parser; only ordinary delta.content is treated as action JSON.
"""

import hashlib
import os
import sqlite3
import stat
import sys
import threading
from pathlib import Path
from typing import Any

import qwen_agent

# ---------------------------------------------------------------------------
# Canonical profiles
# ---------------------------------------------------------------------------

_NON_THINKING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "presence_penalty": 1.5,
    "chat_template_kwargs": {"enable_thinking": False},
}

_THINKING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 0,
    "chat_template_kwargs": {
        "enable_thinking": True,
        "preserve_thinking": True,
        "reasoning_effort": "medium",
    },
}

PROFILES = {
    "non-thinking": _NON_THINKING,
    "thinking": _THINKING,
}

_PROFILE_ALIASES = {
    "a": "non-thinking",
    "b": "thinking",
}

_DEFAULT_PROFILE = "non-thinking"
_PROFILE_SANDBOX_BINDINGS: dict[str, str] = {}
_PROFILE_BINDINGS_LOCK = threading.RLock()


def _default_profile_bindings_path() -> Path:
    if sys.platform == "darwin":
        cache_root = Path.home() / "Library" / "Caches"
    elif os.name == "nt":
        cache_root = Path(
            os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")
        )
    else:
        cache_root = Path.home() / ".cache"
    return cache_root / "qwen-codex-worker" / "profile-bindings.sqlite3"


_PROFILE_BINDINGS_DB_PATH = _default_profile_bindings_path()

# Fields the adapter is allowed to overwrite on a request payload.
_SAMPLING_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "chat_template_kwargs",
)

# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def normalize_profile(profile):
    """Return the canonical profile name for ``profile``.

    Accepts canonical names and single-letter aliases (case-insensitive).
    ``None`` maps to the default profile. Raises ValueError otherwise.
    """
    if profile is None:
        return _DEFAULT_PROFILE
    if not isinstance(profile, str):
        raise ValueError("unknown profile: %r" % (profile,))
    key = profile.strip().lower()
    if key in _PROFILE_ALIASES:
        return _PROFILE_ALIASES[key]
    if key in PROFILES:
        return key
    raise ValueError("unknown profile: %r" % (profile,))


def apply_profile_payload(request, profile=_DEFAULT_PROFILE):
    """Return a copy of ``request`` with the profile's sampling fields applied.

    Only the four sampling fields plus chat_template_kwargs are replaced; every
    other field (including max_tokens) is preserved untouched.
    """
    name = normalize_profile(profile)
    spec = PROFILES[name]
    payload = dict(request)
    for field in _SAMPLING_FIELDS:
        value = spec[field]
        if isinstance(value, dict):
            payload[field] = dict(value)
        else:
            payload[field] = value
    return payload


def _claim_profile_sandbox(profile: str, sandbox: Any) -> None:
    """Persistently bind one sandbox to a single sampling profile."""
    if not isinstance(sandbox, (str, Path)):
        return
    try:
        root = Path(sandbox).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError("profile sandbox must resolve to an existing directory") from exc
    if not root.is_dir():
        raise ValueError("profile sandbox must resolve to an existing directory")
    try:
        metadata = root.stat()
    except OSError:
        raise ValueError("profile sandbox must resolve to an existing directory") from None
    birth_time = getattr(metadata, "st_birthtime_ns", None)
    if birth_time is None:
        st_birthtime = getattr(metadata, "st_birthtime", None)
        if st_birthtime is not None:
            birth_time = int(st_birthtime * 1_000_000_000)
    if metadata.st_ino and birth_time is not None:
        identity = f"{metadata.st_dev}:{metadata.st_ino}:{birth_time}"
    else:
        identity = str(root)
    key = hashlib.sha256(identity.encode("utf-8")).hexdigest()

    with _PROFILE_BINDINGS_LOCK:
        existing = _PROFILE_SANDBOX_BINDINGS.get(key)
        if existing is not None and existing != profile:
            raise _profile_conflict(existing, profile)
        _claim_persistent_profile_binding(key, profile)
        _PROFILE_SANDBOX_BINDINGS[key] = profile


def _profile_conflict(existing: str, requested: str) -> ValueError:
    return ValueError(
        "sandbox is already assigned to the "
        f"{existing} profile; use a clean, separate sandbox for {requested}"
    )


def _assert_private_profile_state(path: Path, *, directory: bool) -> None:
    try:
        metadata = path.lstat()
    except OSError:
        raise ValueError("sandbox profile identity could not be verified") from None
    expected_type = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected_type(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) & 0o077:
        raise ValueError("sandbox profile identity could not be verified")
    if hasattr(os, "getuid") and metadata.st_uid != os.getuid():
        raise ValueError("sandbox profile identity could not be verified")


def _claim_persistent_profile_binding(key: str, profile: str) -> None:
    database = _PROFILE_BINDINGS_DB_PATH
    try:
        database.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        _assert_private_profile_state(database.parent, directory=True)
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(database, flags, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
        _assert_private_profile_state(database, directory=False)
        connection = sqlite3.connect(str(database), timeout=5)
    except (OSError, sqlite3.Error):
        raise ValueError("sandbox profile identity could not be verified") from None

    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS sandbox_profiles ("
            "sandbox_key TEXT PRIMARY KEY, profile TEXT NOT NULL)"
        )
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT profile FROM sandbox_profiles WHERE sandbox_key = ?",
            (key,),
        ).fetchone()
        if row is not None:
            existing = row[0]
            if existing not in PROFILES:
                raise ValueError("sandbox profile identity could not be verified")
            if existing != profile:
                raise _profile_conflict(existing, profile)
        else:
            connection.execute(
                "INSERT INTO sandbox_profiles (sandbox_key, profile) VALUES (?, ?)",
                (key, profile),
            )
        connection.commit()
    except ValueError:
        connection.rollback()
        raise
    except sqlite3.Error:
        connection.rollback()
        raise ValueError("sandbox profile identity could not be verified") from None
    finally:
        connection.close()

async def run_qwen_agent_profile(
    profile: str | None = _DEFAULT_PROFILE, **kwargs: Any
) -> dict[str, Any]:
    """Bind a sandbox to a profile and pass it explicitly to the agent."""
    name = normalize_profile(profile)
    _claim_profile_sandbox(name, kwargs.get("sandbox"))
    try:
        result = await qwen_agent.run_qwen_agent(profile=name, **kwargs)
    except qwen_agent.AgentExecutionFailure as exc:
        result = exc.result
    out = result.as_dict()
    out["profile"] = name
    out.setdefault("protocol_errors", 0)
    out.setdefault("first_token_ms", None)
    out.setdefault("reasoning_tokens", None)
    out.setdefault("response_parse_errors", 0)
    return out
