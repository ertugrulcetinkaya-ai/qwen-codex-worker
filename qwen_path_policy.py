"""Shared policy for sensitive components in caller-selected source paths."""

from pathlib import Path

FORBIDDEN_BASENAMES = frozenset(
    {
        "credentials",
        "credentials.json",
        "passwords",
        "secrets",
        "secrets.json",
        "tokens",
        "tokens.json",
    }
)


def is_forbidden_path(path: str) -> bool:
    return any(
        part.lower().startswith(".env") or part.lower() in FORBIDDEN_BASENAMES
        for part in Path(path).parts
    )
