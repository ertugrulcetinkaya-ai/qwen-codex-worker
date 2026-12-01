"""Host-owned, reviewable handoffs over explicitly selected project paths."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import stat
import tempfile
import uuid
from pathlib import Path
from typing import Any

from qwen_agent import validation_tcp_policy
from qwen_agent_profiles import run_qwen_agent_profile
from qwen_path_policy import is_forbidden_path

MAX_SNAPSHOT_BYTES = 128_000_000
MAX_SNAPSHOT_FILES = 5000
ROOT = Path(tempfile.gettempdir()).resolve() / f"qwen-handoffs-{os.getuid()}"


class HandoffError(ValueError):
    pass


def _root() -> Path:
    ROOT.mkdir(mode=0o700, exist_ok=True)
    info = ROOT.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise HandoffError("handoff storage is not a private owned directory")
    return ROOT


def _rel(value: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise HandoffError("paths must be non-empty relative paths")
    p = Path(value)
    if p.is_absolute() or ".." in p.parts or p.as_posix() in ("", "."):
        raise HandoffError("paths must stay within the target")
    if is_forbidden_path(value) or any(part.casefold() == ".git" for part in p.parts):
        raise HandoffError("sensitive or git metadata path is forbidden")
    return p.as_posix()


def _under(path: str, scope: str) -> bool:
    return path == scope or path.startswith(scope + "/")


def _safe_path(root: Path, relative: str, *, missing: bool = False) -> Path:
    path = root
    for part in Path(relative).parts:
        path = path / part
        try:
            info = path.lstat()
        except FileNotFoundError:
            if missing:
                continue
            raise HandoffError(f"selected path is missing: {relative}") from None
        if stat.S_ISLNK(info.st_mode):
            raise HandoffError(f"symlink is not permitted: {relative}")
    return path


def _read_regular(root: Path, relative: str, limit: int) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    directory = os.open(root, flags | getattr(os, "O_DIRECTORY", 0))
    try:
        parts = Path(relative).parts
        for part in parts[:-1]:
            child = os.open(part, flags | getattr(os, "O_DIRECTORY", 0), dir_fd=directory)
            os.close(directory)
            directory = child
        descriptor = os.open(parts[-1], flags, dir_fd=directory)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise HandoffError("selected file changed type")
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                return stream.read(limit + 1)
        finally:
            os.close(descriptor)
    except OSError as exc:
        raise HandoffError("selected file could not be read safely") from exc
    finally:
        os.close(directory)


def _collect(root: Path, selected: list[str], *, allow_missing: bool = False) -> tuple[dict[str, dict[str, Any]], dict[str, bytes]]:
    entries: dict[str, dict[str, Any]] = {}
    contents: dict[str, bytes] = {}
    total = 0

    def visit(relative: str) -> None:
        nonlocal total
        if relative in entries:
            return
        _rel(relative)
        path = _safe_path(root, relative, missing=allow_missing)
        try:
            info = path.lstat()
        except FileNotFoundError:
            entries[relative] = {"kind": "missing"}
            return
        if stat.S_ISDIR(info.st_mode):
            entries[relative] = {"kind": "directory", "mode": stat.S_IMODE(info.st_mode)}
            for child in sorted(path.iterdir(), key=lambda p: p.name):
                visit(f"{relative}/{child.name}")
        elif stat.S_ISREG(info.st_mode):
            if info.st_size > MAX_SNAPSHOT_BYTES - total:
                raise HandoffError("selected files exceed snapshot size limit")
            data = _read_regular(root, relative, MAX_SNAPSHOT_BYTES - total)
            total += len(data)
            if total > MAX_SNAPSHOT_BYTES:
                raise HandoffError("selected files exceed snapshot size limit")
            entries[relative] = {"kind": "file", "mode": stat.S_IMODE(info.st_mode),
                                 "sha256": hashlib.sha256(data).hexdigest()}
            contents[relative] = data
        else:
            raise HandoffError(f"unsupported selected path type: {relative}")
        if len(entries) > MAX_SNAPSHOT_FILES:
            raise HandoffError("selected paths exceed snapshot count limit")

    for item in selected:
        visit(item)
    return dict(sorted(entries.items())), contents


def _identity(entries: dict[str, Any], head: str | None) -> str:
    value = json.dumps({"entries": entries, "head": head}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(value.encode()).hexdigest()


def _head(root: Path) -> str | None:
    import subprocess
    env = {"PATH": os.defpath, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
                            env=env, capture_output=True, text=True, timeout=10, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _job(job_id: str) -> Path:
    if not isinstance(job_id, str) or len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
        raise HandoffError("invalid handoff id")
    directory = _root() / job_id
    if directory.is_symlink() or not directory.is_dir():
        raise HandoffError("handoff not found")
    marker = directory / "manifest.json"
    if marker.is_symlink() or not marker.is_file():
        raise HandoffError("invalid handoff")
    info = directory.lstat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise HandoffError("handoff directory is not private and owned")
    document = json.loads(marker.read_text(encoding="utf-8"))
    if document.get("version") != 1 or document.get("id") != job_id:
        raise HandoffError("invalid handoff ownership marker")
    return directory


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def prepare(target: str, task: str, write_paths: list[str], read_only: list[str],
            snapshot_paths: list[str], validation_commands: list[str],
            validation_read_paths: list[str], validation_output_paths: list[str],
            validation_loopback_ports: list[int] | None = None,
            validation_loopback: bool = False,
            validation_loopback_deny_ports: list[int] | None = None) -> dict[str, Any]:
    if not isinstance(task, str) or not task.strip():
        raise HandoffError("task must be non-empty")
    if not isinstance(target, str) or not target.strip():
        raise HandoffError("target must be a non-empty path")
    try:
        loopback_ports, _ = validation_tcp_policy(
            validation_loopback,
            () if validation_loopback_ports is None else validation_loopback_ports,
            () if validation_loopback_deny_ports is None else validation_loopback_deny_ports,
        )
    except (ValueError, RuntimeError) as exc:
        raise HandoffError(str(exc)) from exc
    from qwen_input_limits import MAX_TASK_BYTES, MAX_TASK_CHARS, validate_text
    validate_text(task, field="task", max_bytes=MAX_TASK_BYTES, max_chars=MAX_TASK_CHARS)
    for paths in (write_paths, read_only, snapshot_paths, validation_read_paths, validation_output_paths):
        if not isinstance(paths, list) or len(paths) > 64:
            raise HandoffError("path scopes must be arrays of at most 64 paths")
    if not validation_commands or not all(isinstance(c, str) and c.strip() for c in validation_commands):
        raise HandoffError("at least one trusted validation command is required")
    from qwen_agent import ValidationPolicy
    ValidationPolicy.from_commands(validation_commands)
    if not write_paths or not snapshot_paths:
        raise HandoffError("write_paths and snapshot_paths must be non-empty")
    write = [_rel(p) for p in write_paths]
    reads = [_rel(p) for p in read_only]
    snapshots = list(dict.fromkeys(_rel(p) for p in snapshot_paths))
    validation_reads = [_rel(p) for p in validation_read_paths]
    outputs = [_rel(p) for p in validation_output_paths]
    for path in write + reads + validation_reads + outputs:
        if not any(_under(path, selected) for selected in snapshots):
            raise HandoffError(f"scope is not included in snapshot_paths: {path}")
    target_root = Path(target).expanduser().resolve(strict=True)
    if not target_root.is_dir():
        raise HandoffError("target must be a directory")
    entries, contents = _collect(target_root, snapshots, allow_missing=True)
    for path in reads + validation_reads:
        if entries.get(path, {}).get("kind") not in ("file", "directory"):
            raise HandoffError(f"required scope does not exist: {path}")
    for path in outputs:
        if entries.get(path, {}).get("kind") == "file":
            raise HandoffError("validation output paths must be directories")
    head = _head(target_root)
    confirm, _ = _collect(target_root, snapshots, allow_missing=True)
    if confirm != entries or _head(target_root) != head:
        raise HandoffError("target changed while preparing the handoff")
    job_id = uuid.uuid4().hex
    job = _root() / job_id
    job.mkdir(mode=0o700)
    try:
        for part in ("base", "work"):
            tree = job / part
            tree.mkdir()
            for path, entry in entries.items():
                destination = tree / path
                if entry["kind"] == "directory":
                    destination.mkdir(parents=True, exist_ok=True)
                    destination.chmod(entry["mode"])
                elif entry["kind"] == "missing":
                    destination.parent.mkdir(parents=True, exist_ok=True)
                elif entry["kind"] == "file":
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(contents[path])
                    destination.chmod(entry["mode"])
        for output in outputs:
            (job / "work" / output).mkdir(parents=True, exist_ok=True)
        manifest = {"version": 1, "id": job_id, "target": str(target_root), "task": task,
                    "write_paths": write, "read_only": reads, "snapshot_paths": snapshots,
                    "validation_commands": validation_commands, "validation_read_paths": validation_reads,
                    "validation_output_paths": outputs, "entries": entries, "head": head,
                    "validation_loopback_ports": loopback_ports,
                    "validation_loopback": validation_loopback,
                    "validation_loopback_deny_ports": validation_loopback_deny_ports or [],
                    "baseline_id": _identity(entries, head), "state": "prepared"}
        _write_json(job / "manifest.json", manifest)
        (job / "lock").touch(mode=0o600)
    except BaseException:
        shutil.rmtree(job)
        raise
    return {"handoff_id": job_id, "baseline_id": manifest["baseline_id"], "state": "prepared"}


def _lock(job: Path) -> int:
    fd = os.open(job / "lock", os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise HandoffError("handoff is already in use") from None
    return fd


def _patch(job: Path, manifest: dict[str, Any]) -> tuple[list[str], bytes, dict[str, Any]]:
    baseline = manifest["entries"]
    current, current_data = _collect(job / "work", manifest["snapshot_paths"], allow_missing=True)
    outputs = manifest["validation_output_paths"]
    changed = sorted(p for p in set(baseline) | set(current)
                     if baseline.get(p) != current.get(p) and not any(_under(p, o) for o in outputs))
    for path in changed:
        if not any(_under(path, scope) for scope in manifest["write_paths"]):
            raise HandoffError(f"change outside writable scopes: {path}")
    files = [p for p in changed if baseline.get(p, {}).get("kind") == "file"
             or current.get(p, {}).get("kind") == "file"]
    for path in changed:
        before = baseline.get(path, {})
        after = current.get(path, {})
        if before.get("kind") == after.get("kind") == "directory" and before != after:
            raise HandoffError("directory permission changes are unsupported")
        if (before.get("kind") == "directory" or after.get("kind") == "directory") and not any(
            _under(name, path) for name in files
        ):
            raise HandoffError("empty-directory changes are unsupported")
    import subprocess
    chunks: list[bytes] = []
    env = {"PATH": os.defpath, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
    for path in files:
        old = baseline.get(path, {"kind": "missing"})
        new = current.get(path, {"kind": "missing"})
        if old["kind"] not in ("file", "missing") or new["kind"] not in ("file", "missing"):
            raise HandoffError("file type changes are unsupported")
        for entry in (old, new):
            if entry["kind"] == "file" and entry.get("mode") not in (0o644, 0o755):
                raise HandoffError("file permissions cannot be represented safely by a Git patch")
        before_path = "base/" + path if old["kind"] == "file" else "/dev/null"
        after_path = "work/" + path if new["kind"] == "file" else "/dev/null"
        proc = subprocess.run(
            ["git", "-c", "core.quotePath=true", "diff", "--no-index", "--binary",
             "--no-ext-diff", "--no-textconv", "--", before_path, after_path],
            cwd=job, env=env, capture_output=True, check=False,
        )
        if proc.returncode not in (0, 1) or not proc.stdout:
            raise HandoffError("could not create complete patch")
        in_header = True
        for line in proc.stdout.splitlines(keepends=True):
            if line.startswith((b"@@ ", b"GIT binary patch")):
                in_header = False
            if in_header and line.startswith((b"diff --git ", b"--- ", b"+++ ", b"Binary files ")):
                line = line.replace(b"a/base/", b"a/").replace(b"b/work/", b"b/")
                line = line.replace(b"a/work/", b"a/").replace(b"b/base/", b"b/")
            chunks.append(line)
    expected = {path: current.get(path, {"kind": "missing"}) for path in files}
    return files, b"".join(chunks), expected



async def run(job_id: str, *, resume: bool = False, profile: str = "non-thinking",
              job_timeout_seconds: float = 900,
              max_actions: int | None = None) -> dict[str, Any]:
    job = _job(job_id)
    fd = _lock(job)
    try:
        manifest = json.loads((job / "manifest.json").read_text())
        if manifest["state"] == "applied":
            raise HandoffError("handoff was already applied")
        if resume and manifest["state"] == "prepared":
            raise HandoffError("handoff has not run yet")
        manifest["state"] = "running"
        _write_json(job / "manifest.json", manifest)
        captured: list[tuple[list[str], bytes, dict[str, Any]]] = []

        def capture_validated_patch() -> None:
            captured.append(_patch(job, manifest))

        try:
            result = await run_qwen_agent_profile(
                profile=profile, task=manifest["task"], sandbox=str(job / "work"),
                allow=manifest["write_paths"], read_only=manifest["read_only"],
                allowed_commands=[], validation_commands=manifest["validation_commands"],
                validation_read_paths=manifest["validation_read_paths"],
                validation_output_paths=manifest["validation_output_paths"],
                post_edit_commands=[], resume=resume, job_timeout_seconds=job_timeout_seconds,
                _on_validated=capture_validated_patch,
                **({"max_actions": max_actions} if max_actions is not None else {}),
                _validation_loopback_ports=tuple(manifest.get("validation_loopback_ports", ())),
                _validation_loopback=(
                    manifest.get("validation_loopback", False)
                    if "validation_loopback_deny_ports" in manifest else False
                ),
                _validation_loopback_deny_ports=tuple(manifest.get("validation_loopback_deny_ports", ())),
            )
        except BaseException:
            manifest["state"] = "interrupted"
            _write_json(job / "manifest.json", manifest)
            raise
        if result.get("status") != "validated" or result.get("validated") is not True:
            manifest["state"] = "interrupted"
            _write_json(job / "manifest.json", manifest)
            return {"handoff_id": job_id, "baseline_id": manifest["baseline_id"],
                    "state": "interrupted", "validation": result}
        if len(captured) != 1:
            manifest["state"] = "interrupted"
            _write_json(job / "manifest.json", manifest)
            raise HandoffError("validated snapshot was not captured under the sandbox lock")
        paths, patch, expected = captured[0]
        if not paths:
            manifest["state"] = "interrupted"
            _write_json(job / "manifest.json", manifest)
            raise HandoffError("validated handoff has no changes")
        patch_path = job / "review.patch"
        patch_path.write_bytes(patch)
        digest = hashlib.sha256(patch).hexdigest()
        manifest.update(state="ready", patch_sha256=digest, changed_paths=paths,
                        expected_files=expected)
        _write_json(job / "manifest.json", manifest)
        return {"handoff_id": job_id, "baseline_id": manifest["baseline_id"], "state": "ready",
                "validation": result, "changed_paths": paths, "patch_path": str(patch_path),
                "patch_sha256": digest}
    finally:
        os.close(fd)


def apply(job_id: str, patch_sha256: str) -> dict[str, Any]:
    import subprocess
    job = _job(job_id)
    fd = _lock(job)
    try:
        manifest = json.loads((job / "manifest.json").read_text())
        if manifest["state"] != "ready":
            raise HandoffError("handoff is not ready or was already applied")
        patch = (job / "review.patch").read_bytes()
        digest = hashlib.sha256(patch).hexdigest()
        if digest != patch_sha256 or digest != manifest["patch_sha256"]:
            raise HandoffError("reviewed patch digest does not match")
        target = Path(manifest["target"])
        if target.is_symlink() or not target.is_dir() or target.resolve(strict=True) != target:
            raise HandoffError("target identity changed; patch was retained")
        entries, _ = _collect(target, manifest["snapshot_paths"], allow_missing=True)
        if _identity(entries, _head(target)) != manifest["baseline_id"]:
            raise HandoffError("target changed since handoff; patch was retained")
        env = {"PATH": os.defpath, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
        isolated_git = job / "apply.git"
        if isolated_git.exists() and (isolated_git.is_symlink() or not isolated_git.is_dir()):
            raise HandoffError("invalid host apply repository")
        initialized = subprocess.run(
            ["git", "init", "--bare", "--quiet", "--template=", str(isolated_git)],
            cwd=job, env=env, capture_output=True, text=True, check=False,
        )
        if initialized.returncode:
            raise HandoffError("could not initialize host apply repository")
        for extra in (["--check"], []):
            proc = subprocess.run(["git", "--git-dir=" + str(isolated_git),
                                   "--work-tree=" + str(target), "apply", *extra,
                                   "--", str(job / "review.patch")],
                                  cwd=target, env=env, capture_output=True, text=True,
                                  umask=0o022, check=False)
            if proc.returncode:
                raise HandoffError("patch application failed; patch retained: " + proc.stderr[-2000:])
        observed, _ = _collect(target, manifest["changed_paths"], allow_missing=True)
        if observed != manifest["expected_files"]:
            raise HandoffError("applied target does not match reviewed validated state; patch retained")
        manifest["state"] = "applied"
        _write_json(job / "manifest.json", manifest)
        return {"handoff_id": job_id, "state": "applied", "changed_paths": manifest["changed_paths"]}
    finally:
        os.close(fd)


def cleanup(job_id: str) -> dict[str, str]:
    job = _job(job_id)
    fd = _lock(job)
    try:
        shutil.rmtree(job)
    finally:
        os.close(fd)
    return {"handoff_id": job_id, "state": "cleaned"}
