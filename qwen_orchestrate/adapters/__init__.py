"""Offline setup and acceptance command adapters."""

import json
import os
import re
import shutil
from pathlib import Path
from urllib.parse import unquote, urlsplit


def _pins(text):
    blocks = re.split(r"(?m)^  ([a-z][a-z0-9_]*):\n", text.partition("\nsdks:")[0])
    return {
        name: tuple(line for line in entry.splitlines() if not line.startswith("    dependency:"))
        for name, entry in zip(blocks[1::2], blocks[2::2], strict=True)
    }


def _pure_flutter(worktree, dependencies):
    pubspec = worktree / "pubspec.yaml"
    original = pubspec.read_text()
    sections = {
        "environment": {"sdk", "flutter"},
        "dependencies": {*dependencies, "flutter"},
        "dev_dependencies": {"flutter_test"},
    }
    lines = [next(line for line in original.splitlines() if line.startswith("name: ")),
             "publish_to: none"]
    section = ""
    include = False
    for line in original.splitlines():
        if line and not line.startswith(" "):
            section = line.removesuffix(":")
            include = False
            if section in sections:
                lines.append(line)
        elif section in sections and line.strip():
            if line.startswith("  ") and not line.startswith("   "):
                include = line.strip().partition(":")[0] in sections[section]
            if include:
                lines.append(line)
    pubspec.write_text("\n".join(lines) + "\n")


def _vendor_flutter(worktree):
    config = worktree / ".dart_tool/package_config.json"
    contents = json.loads(config.read_text())
    for package in contents["packages"]:
        uri = urlsplit(package["rootUri"])
        source = Path(unquote(uri.path))
        if uri.scheme != "file" or "hosted" not in source.parts:
            continue
        vendor = worktree / ".pilot-deps" / source.name
        vendor.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / "pubspec.yaml", vendor / "pubspec.yaml")
        if (source / "lib").is_dir():
            shutil.copytree(source / "lib", vendor / "lib", dirs_exist_ok=True)
        package["rootUri"] = os.path.relpath(vendor, config.parent)
    config.write_text(json.dumps(contents, indent=2) + "\n")


class Flutter:
    tools = ("flutter",)
    generated = (".dart_tool", "build")

    def setup(self, worktree, cfg, call):
        pure = cfg.get("flutter_pure_dependencies")
        if pure is not None:
            lock = worktree / "pubspec.lock"
            pins = _pins(lock.read_text())
            _pure_flutter(worktree, pure)
        call(["flutter", "pub", "get", "--offline"], worktree)
        if pure is not None:
            resolved = _pins(lock.read_text())
            if not resolved or any(pins.get(name) != pin for name, pin in resolved.items()):
                raise ValueError("projected dependencies differ from pinned Flutter lockfile")
        _vendor_flutter(worktree)
        for name in (*self.generated, ".pilot-deps"):
            (worktree / name).mkdir(exist_ok=True)

    def wrap(self, cmd, cfg):
        return cmd

    def check_tools(self):
        return self.tools


class PythonUV:
    tools = ("uv",)
    generated = ()

    def setup(self, worktree, cfg, call):
        if "uv_requirements" in cfg:
            call(["uv", "venv", "--offline"], worktree)
            call(["uv", "pip", "sync", "--offline", cfg["uv_requirements"]], worktree)
        else:
            call(["uv", "sync", "--frozen", "--offline"], worktree)

    def wrap(self, cmd, cfg):
        if cmd[0] == "uv":
            return cmd
        if "uv_requirements" in cfg:
            return ("uv", "run", "--offline", "--no-project", *cmd)
        return ("uv", "run", "--offline", "--no-sync", *cmd)

    def check_tools(self):
        return self.tools


class Node:
    tools = ("node", "npm", "npx")
    generated = ()

    def setup(self, worktree, cfg, call):
        call(["npm", "ci", "--offline", "--no-audit"], worktree)

    def wrap(self, cmd, cfg):
        return cmd if cmd[0] in self.tools else ("npm", "run", *cmd)

    def check_tools(self):
        return self.tools


ADAPTERS = {"flutter": Flutter(), "python-uv": PythonUV(), "node": Node()}
