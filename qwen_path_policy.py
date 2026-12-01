"""Shared policy for sensitive components in caller-selected source paths."""

import re
from pathlib import Path

FORBIDDEN_BASENAMES = frozenset(
    {
        ".ssh",
        ".aws",
        ".gnupg",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "key.properties",
        "credentials",
        "credentials.json",
        "passwords",
        "secrets",
        "secrets.json",
        "tokens",
        "tokens.json",
    }
)


FORBIDDEN_PREFIXES = (".env", "id_rsa", "id_ed25519")
FORBIDDEN_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore")


def is_forbidden_path(path: str) -> bool:
    return any(
        part in FORBIDDEN_BASENAMES
        or part.startswith(FORBIDDEN_PREFIXES)
        or part.endswith(FORBIDDEN_SUFFIXES)
        for part in (component.casefold() for component in Path(path).parts)
    )


def forbidden_path_component_regex() -> str:
    """Return the same path-component rules for the macOS command sandbox."""
    def insensitive(value: str) -> str:
        return "".join(
            f"[{char.lower()}{char.upper()}]" if char.isascii() and char.isalpha()
            else re.escape(char)
            for char in value
        )

    return "|".join([
        *(insensitive(name) for name in sorted(FORBIDDEN_BASENAMES)),
        *(insensitive(prefix) + "[^/]*" for prefix in FORBIDDEN_PREFIXES),
        *("[^/]*" + insensitive(suffix) for suffix in FORBIDDEN_SUFFIXES),
    ])
