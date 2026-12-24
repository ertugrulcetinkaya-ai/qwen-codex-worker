"""JSON-only CLI and detached batch execution."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from . import core
from .adapters import ADAPTERS
from .spec import identifier, load_json


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse(argv):
    parser = Parser(prog="qwen-orchestrate", add_help=False)
    commands = parser.add_subparsers(dest="cmd", required=True, parser_class=Parser)
    for name in ("preflight", "start", "status", "cleanup", "new-job", "_batch"):
        sub = commands.add_parser(name, add_help=False)
        sub.add_argument("--job", required=True)
        if name == "preflight":
            sub.add_argument("--phase", choices=("run", "apply"), default="run")
        if name in {"start", "_batch"}:
            sub.add_argument("phase", choices=("run", "apply"))
            sub.add_argument("--tasks")
            sub.add_argument("--dry-run", action="store_true")
        if name == "_batch":
            sub.add_argument("--lock-fd", type=int, required=True)
        if name == "new-job":
            sub.add_argument("--project", required=True)
    return parser.parse_args(argv)


def jobs_home():
    return Path(os.environ.get("QWEN_JOBS_HOME", "~/Tools/qwen-jobs")).expanduser().resolve()


def preflight(job, cfg, specs, phase, *, dry_run=False):
    tools = ["git", *ADAPTERS[cfg["adapter"]].check_tools()]
    if phase == "apply":
        tools.append("gh")
    missing = [tool for tool in tools if not shutil.which(tool)]
    if missing:
        raise ValueError("missing tools: " + ", ".join(missing))
    log = job / "preflight.log"
    for spec in specs:
        if not core.repo_path(spec).is_dir():
            raise ValueError(f"{spec['id']}: repo_path does not exist")
        core.revision(spec, log)
        if phase == "apply":
            core.base_branch(spec)
    checks = {"phase": phase, "tasks": [spec["id"] for spec in specs]}
    if phase == "apply":
        # Auth status can contain account details. Report only success or failure.
        result = subprocess.run(
            ["gh", "auth", "status", "--hostname", "github.com"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=False,
        )
        if result.returncode:
            raise ValueError("gh authentication unavailable")
        checks["gh_auth"] = True
    elif not dry_run:
        endpoint = os.environ.get("QWEN_BASE_URL", "http://127.0.0.1:8000/v1")
        try:
            with urllib.request.urlopen(endpoint.rstrip("/") + "/models", timeout=8):
                pass
        except urllib.error.HTTPError as exc:
            if exc.code not in {401, 403}:
                raise ValueError(f"oMLX health check returned HTTP {exc.code}") from None
        except OSError:
            raise ValueError("oMLX unavailable") from None
        checks["omlx"] = "up"
    return checks


def lock(job, *, shared=False):
    handle = (job / ".lock").open("ab")
    try:
        fcntl.flock(handle, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def read_state(job):
    path = job / "state.json"
    return load_json(path) if path.exists() else {"tasks": {}}


def run_batch(job, cfg, specs, args):
    state_path = job / "state.json"
    state = read_state(job)
    state.update(running=True, pid=os.getpid(), phase=args.phase)
    core.atomic_json(state_path, state)
    try:
        preflight(job, cfg, specs, args.phase, dry_run=args.dry_run)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        state.update(running=False, error=str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
        core.atomic_json(state_path, state)
        raise
    state.pop("error", None)
    for spec in specs:
        name = spec["id"]
        out = job / "runs" / name
        out.mkdir(parents=True, exist_ok=True)
        log = out / "run.log"
        previous = load_json(out / "result.json") if (out / "result.json").exists() else {}
        view = state["tasks"].setdefault(name, {})
        view[args.phase] = "running"
        core.atomic_json(state_path, state)
        try:
            if args.phase == "run":
                # Preserve reviewed or approved artifacts across repeated start commands.
                current = previous.get("spec_sha256") == spec["spec_sha256"]
                if previous.get("patch_sha256") and not current and not args.dry_run:
                    core.archive_superseded(out, previous)
                    previous = {}
                if previous.get("patch_sha256"):
                    result = {"status": previous.get("run_status", "awaiting_review")}
                else:
                    result = core.run_task(job, spec, cfg, out, log, dry_run=args.dry_run)
            else:
                result = core.apply_task(job, spec, cfg, out, log)
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            with log.open("a") as stream:
                stream.write(f"{type(exc).__name__}: {exc}\n")
            key = "status" if args.phase == "run" else "apply_status"
            result = {key: "error", "error_type": type(exc).__name__}
        previous.update(result)
        if args.phase == "run":
            previous["run_status"] = result["status"]
        else:
            previous["status"] = result["apply_status"]
        core.atomic_json(out / "result.json", previous)
        view[args.phase] = result.get("apply_status" if args.phase == "apply" else "status")
        if args.phase == "apply" and result.get("pr_url"):
            view["pr_url"] = result["pr_url"]
        core.atomic_json(state_path, state)
    state["running"] = False
    core.atomic_json(state_path, state)
    return state


def dispatch(args):
    home = jobs_home()
    name = identifier(args.job, "job")
    job = home / name
    state_path = job / "state.json"
    if args.cmd == "new-job":
        project = identifier(args.project, "project")
        (home / "projects").mkdir(parents=True, exist_ok=True)
        job.mkdir(mode=0o700)
        for directory in ("specs", "runs", "worktrees"):
            (job / directory).mkdir()
        core.atomic_json(job / "job.json", {"project": project, "tasks": []})
        core.atomic_json(state_path, {"running": False, "tasks": {}})
        return {"path": str(job)}
    if args.cmd == "status":
        if not (job / "job.json").is_file():
            raise ValueError("job.json not found")
        probe = lock(job, shared=True)
        running = probe is None
        if probe is not None:
            probe.close()
        return {**read_state(job), "running": running, "state": str(state_path)}

    job, cfg, specs = core.load_job(home, name, getattr(args, "tasks", None))
    if args.cmd == "preflight":
        return preflight(job, cfg, specs, args.phase)
    if args.cmd == "_batch":
        with os.fdopen(args.lock_fd, "ab") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run_batch(job, cfg, specs, args)
    guard = lock(job)
    if guard is None:
        raise ValueError("job already running")
    with guard:
        if args.cmd == "cleanup":
            core.cleanup(job, specs, job / "cleanup.log")
            return {"cleaned": True}
        if args.dry_run and args.phase != "run":
            raise ValueError("--dry-run is available only for start run")
        argv = [
            sys.executable, "-m", "qwen_orchestrate", "_batch", args.phase,
            "--job", name, "--lock-fd", str(guard.fileno()),
        ]
        if args.tasks is not None:
            argv.extend(["--tasks", args.tasks])
        if args.dry_run:
            argv.append("--dry-run")
        with (job / "batch.log").open("ab") as out:
            proc = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=(guard.fileno(),),
            )
        return {"pid": proc.pid, "state": str(state_path)}


def main(argv=None):
    args = None
    try:
        args = parse(sys.argv[1:] if argv is None else argv)
        payload = {"ok": True, "cmd": args.cmd, "job": args.job, **dispatch(args)}
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        payload = {
            "ok": False, "cmd": args.cmd if args else None, "job": args.job if args else None,
            "error": str(exc) if isinstance(exc, ValueError) else type(exc).__name__,
        }
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return 0 if payload["ok"] else 1
