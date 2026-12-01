"""Load trusted central project settings and validate job specifications."""

import json
import re
import shlex
from pathlib import Path

from qwen_path_policy import is_forbidden_path


def identifier(value, field):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"{field} must be a simple identifier")
    return value


def string(obj, key):
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")
    return value


def array(obj, key):
    value = obj.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be an array")
    return value


def path_name(value):
    if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
        raise ValueError("scope must be a normalized relative path")
    path = Path(value)
    if (not path.parts or path.is_absolute() or path.as_posix() != value
            or ".." in path.parts or ".git" in path.parts or is_forbidden_path(value)):
        raise ValueError(f"invalid or restricted scope: {value}")
    return value


def command(value):
    if isinstance(value, str):
        if any(char in value for char in (";", "|", "&", ">", "<", "$", "`", "\n")):
            raise ValueError("commands must be argv without shell operators")
        value = shlex.split(value)
    if not isinstance(value, list) or not value or not all(
        isinstance(arg, str) and arg and "\0" not in arg for arg in value
    ):
        raise ValueError("command must be a nonempty argv or shell-free command string")
    return tuple(value)


def within(path, scopes):
    return any(path == scope or path.startswith(scope + "/") for scope in scopes)


def load_json(path):
    try:
        result = json.loads(path.read_text())
    except FileNotFoundError:
        raise ValueError(f"missing {path.name}") from None
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return result


def project_config(path):
    cfg = load_json(path)
    if cfg.get("adapter") not in {"flutter", "python-uv", "node"}:
        raise ValueError("adapter must be flutter, python-uv or node")
    if type(cfg.get("validation_loopback")) is not bool:
        raise ValueError("validation_loopback must be a boolean")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", string(cfg, "gh_repo")):
        raise ValueError("gh_repo must have form owner/name")
    cfg["setup_commands"] = [command(item) for item in array(cfg, "setup_commands")]
    cfg["dependency_paths"] = [path_name(item) for item in array(cfg, "dependency_paths")]
    cfg["allowed_validation_commands"] = [
        (command(item["prefix"]), True) if isinstance(item, dict) and set(item) == {"prefix"}
        else (command(item), False) for item in array(cfg, "allowed_validation_commands")
    ]
    if "uv_requirements" in cfg:
        path_name(cfg["uv_requirements"])
    if "flutter_pure_dependencies" in cfg:
        for dep in array(cfg, "flutter_pure_dependencies"):
            identifier(dep, "Flutter dependency")
    return cfg


def task_spec(path, cfg, task_id):
    obj = load_json(path)
    if string(obj, "id") != task_id:
        raise ValueError(f"spec id must match {task_id}")
    for key in ("repo_path", "base_ref", "task", "pr_title"):
        string(obj, key)
    if obj["base_ref"].startswith("-"):
        raise ValueError("base_ref cannot begin with a dash")
    for key in ("write_paths", "read_paths"):
        obj[key] = [path_name(item) for item in array(obj, key)]
    if not obj["write_paths"]:
        raise ValueError("write_paths must be nonempty")
    if any(within(w, [r]) or within(r, [w]) for w in obj["write_paths"] for r in obj["read_paths"]):
        raise ValueError("write_paths and read_paths must not overlap")
    acceptance = obj.get("acceptance")
    if not isinstance(acceptance, dict):
        raise ValueError("acceptance must be an object with command")
    argv = command(acceptance.get("command"))
    if not any(argv == rule or (prefix and argv[:len(rule)] == rule)
               for rule, prefix in cfg["allowed_validation_commands"]):
        raise ValueError("acceptance.command is not allowed by the project")
    acceptance["command"] = argv
    if "test_file" in acceptance:
        fixture = acceptance["test_file"]
        if isinstance(fixture, dict) and set(fixture) == {"source", "target"}:
            path_name(fixture["source"])
            fixture = fixture["target"]
        fixture = path_name(fixture)
        if within(fixture, obj["write_paths"]):
            raise ValueError("acceptance.test_file must be read-only")
    if type(obj.get("max_actions", 25)) is not int or not 1 <= obj.get("max_actions", 25) <= 200:
        raise ValueError("max_actions must be an integer between 1 and 200")
    for key in ("branch_name", "pr_body", "base_branch"):
        if key in obj:
            string(obj, key)
    return obj
