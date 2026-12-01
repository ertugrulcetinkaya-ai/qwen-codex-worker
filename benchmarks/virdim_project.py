"""Prepare asset-free Virdim benchmark targets from trusted Git and Pub inputs."""

import io
import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

VIRDIM_REPOSITORY = "https://github.com/ertugrulcetinkaya-ai/virdim"
OUTPUT_PATHS = [".dart_tool", "build"]
BASE_PATHS = ["lib", "pubspec.yaml", "pubspec.lock"]


def _path(value):
    path = Path(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise ValueError("manifest paths must be normalized relative paths")
    return path


def load_task(manifest_path):
    task = json.loads(manifest_path.read_text())
    if task["version"] != 1 or task["repository"] != VIRDIM_REPOSITORY:
        raise ValueError("expected a version 1 Virdim manifest")
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", task["id"]):
        raise ValueError("invalid task ID")
    if not re.fullmatch(r"[0-9a-f]{40}", task["revision"]):
        raise ValueError("expected a full Git revision")
    if type(task["validation_loopback"]) is not bool:
        raise ValueError("validation_loopback must be a boolean")

    for key in ("write_paths", "read_paths"):
        paths = task[key]
        if not isinstance(paths, list) or len(paths) != len(set(paths)):
            raise ValueError(f"{key} must list distinct files")
        for name in paths:
            path = _path(name)
            allowed_dart = path.parts[0] == "lib" or (
                key == "read_paths" and path.parts[0] == "test"
            )
            if not (allowed_dart and path.suffix == ".dart") and not (
                key == "read_paths" and name in BASE_PATHS[1:]
            ):
                raise ValueError(f"unsupported {key} entry: {name}")
    if not task["write_paths"] or set(task["write_paths"]) & set(task["read_paths"]):
        raise ValueError("write paths must be nonempty and disjoint from read paths")

    acceptance = task["acceptance"]
    fixture = _path(acceptance["fixture"])
    target = _path(acceptance["target"])
    if fixture.parent != Path("tasks") or fixture.suffix != ".dart":
        raise ValueError("expected a Dart fixture under tasks/")
    if target != Path("test/managed_handoff_benchmark") / fixture.name:
        raise ValueError("acceptance target must match the fixture in the benchmark test directory")
    if acceptance["argv"] != ["flutter", "test", "--no-pub", "--reporter", "expanded", str(target)]:
        raise ValueError("expected a single expanded Flutter acceptance test")
    baseline = acceptance["baseline"]
    if baseline["exit"] != 1 or not baseline["markers"] or not all(
        isinstance(marker, str) and marker for marker in baseline["markers"]
    ):
        raise ValueError("expected test exit 1 and nonempty baseline failure markers")
    return task


def _dependency_pins(lockfile):
    blocks = re.split(r"(?m)^  ([a-z][a-z0-9_]*):\n", lockfile.partition("\nsdks:")[0])
    return {
        name: tuple(line for line in entry.splitlines() if not line.startswith("    dependency:"))
        for name, entry in zip(blocks[1::2], blocks[2::2], strict=True)
    }


def _project_pubspec(pubspec):
    original = pubspec.read_text()
    sections = {
        "environment": {"sdk", "flutter"},
        "dependencies": {"characters", "crypto", "flutter", "path", "timezone", "unorm_dart"},
        "dev_dependencies": {"flutter_test"},
    }
    # Keep constraints from the pinned source and omit platform plugins whose
    # native build hooks are unused by these pure-Dart acceptance tests.
    lines = ["name: virdim", "publish_to: none"]
    active = include = False
    for line in original.splitlines():
        if line and not line.startswith(" "):
            section = line.removesuffix(":")
            active = section in sections
            if active:
                allowed = sections[section]
                lines.append(line)
        elif active and line.strip():
            if line.startswith("  ") and not line.startswith("   "):
                include = line.strip().partition(":")[0] in allowed
            if include:
                lines.append(line)
    pubspec.write_text("\n".join(lines) + "\n")


def _vendor_hosted_packages(target):
    config = target / ".dart_tool/package_config.json"
    contents = json.loads(config.read_text())
    for package in contents["packages"]:
        uri = urlsplit(package["rootUri"])
        package_root = Path(unquote(uri.path))
        if uri.scheme != "file" or "hosted" not in package_root.parts:
            continue
        vendor = target / ".pilot-deps" / package_root.name
        vendor.mkdir(parents=True)
        shutil.copyfile(package_root / "pubspec.yaml", vendor / "pubspec.yaml")
        if (package_root / "lib").is_dir():
            shutil.copytree(package_root / "lib", vendor / "lib")
        package["rootUri"] = os.path.relpath(vendor, config.parent)
    config.write_text(json.dumps(contents, indent=2) + "\n")


def prepare_target(upstream, task, target, fixture, call):
    extra_reads = [name for name in task["read_paths"] if name.startswith("test/")]
    archive_paths = [*BASE_PATHS, *extra_reads]
    archive = subprocess.check_output(
        ["git", "-C", str(upstream), "archive", task["revision"], "--", *archive_paths]
    )
    target.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        source.extractall(target, filter="data")
    for name in [*task["write_paths"], *task["read_paths"]]:
        path = target / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"declared source is not a regular file: {name}")

    _project_pubspec(target / "pubspec.yaml")
    lockfile = target / "pubspec.lock"
    pinned = _dependency_pins(lockfile.read_text())

    test_path = task["acceptance"]["target"]
    destination = target / test_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fixture, destination)

    code, _, stdout, stderr = call(["flutter", "--version", "--machine"], target, 30)
    if code or json.loads(stdout)["frameworkVersion"] != task["flutter"]:
        raise SystemExit("incorrect Flutter SDK version for Virdim benchmark")
    code, _, stdout, stderr = call(
        ["flutter", "pub", "get", "--offline"], target, 120
    )
    if code:
        raise SystemExit("offline Flutter dependency setup failed:\n" + stdout + stderr)
    resolved = _dependency_pins(lockfile.read_text())
    if not resolved or any(pinned.get(name) != pin for name, pin in resolved.items()):
        raise SystemExit("projected Flutter dependencies differ from Virdim's pinned lockfile")
    _vendor_hosted_packages(target)
    for path in OUTPUT_PATHS:
        (target / path).mkdir(exist_ok=True)

    snapshot = [*archive_paths, test_path, ".pilot-deps", *OUTPUT_PATHS]
    return snapshot


def tracked_contents(target, sha):
    """Record files the client must leave intact, excluding Flutter output."""
    contents = {}
    for path in target.rglob("*"):
        relative = path.relative_to(target)
        if relative.parts[0] in OUTPUT_PATHS:
            continue
        if path.is_symlink():
            contents[str(relative)] = None
        elif path.is_file():
            contents[str(relative)] = sha(path)
    return contents
