# Qwen orchestrator

Use Qwen only when the user explicitly requests it. Claude writes the spec,
reviews the patch and records approval. Codex runs the command the user gives it.
The orchestrator uses separate worktrees, validates the patch and publishes only
approved changes to a new branch with a draft PR. It never merges.

Install the command in the worker repository with `uv sync --locked`.
`python -m qwen_orchestrate` exposes the same CLI. Each invocation emits one JSON
line. Child output goes to the job logs. The machine-readable status comes from
`state.json`, with a job lock used to determine whether work is still running.

## Commands

```sh
qwen-orchestrate new-job --job pilot --project virdim
qwen-orchestrate preflight --job pilot --phase run
qwen-orchestrate start run --job pilot --tasks search-punctuation
qwen-orchestrate status --job pilot
qwen-orchestrate preflight --job pilot --phase apply
qwen-orchestrate start apply --job pilot --tasks search-punctuation
qwen-orchestrate status --job pilot
qwen-orchestrate cleanup --job pilot
```

After `new-job`, add task IDs to `job.json` and write a spec for each ID.
A normal run records the baseline exit, then makes at most two handoff attempts.
Acceptance for a new patch runs only in the managed handoff sandbox at this stage.
A successful validation writes `patch.diff` and `patch.sha256` and sets
`awaiting_review`. Changing the spec and starting the run again moves the earlier
patch and approval to `runs/<task>/superseded/` and creates a new patch. An exhausted run reports `qwen_failed` and suggests a
human-selected fallback in the result. It does not launch that fallback.
Review the patch and independently check its SHA-256 before writing that value
to `runs/<task>/APPROVED`. Apply checks the approval, patch and recorded spec
identity before it creates a branch. Setup and the same acceptance test run in
the new worktree before commit and push. A failed apply removes its
local branch so it can be started again. A publish failure after the push leaves the
remote branch, which must be deleted before a retry. The task log shows the last completed command.
Cleanup removes the job's registered worktrees and preserves all review evidence.

`start run --dry-run` performs worktree setup and baseline only. It skips oMLX
and handoff. Standalone `preflight --phase apply` checks GitHub authentication
and skips oMLX. Normal `preflight --phase run` checks the endpoint configured by
`QWEN_BASE_URL` (default `http://127.0.0.1:8000/v1`). The handoff uses the
installed worker's model configuration, including `QWEN_MODEL` if set.

## Job and spec

`QWEN_JOBS_HOME` defaults to `~/Tools/qwen-jobs`.

```text
projects/<project>.json
<job>/job.json
<job>/specs/<task>.json
<job>/runs/<task>/{patch.diff,patch.sha256,run.log,result.json,APPROVED}
<job>/state.json
<job>/worktrees/
```

A job has `{"project":"virdim","tasks":["search-punctuation"]}`. A spec contains
`id`, `repo_path`, `base_ref`, `write_paths`, `read_paths`, a `task` string,
`acceptance.command` and `pr_title`. Optional fields include `max_actions`
(default 25), `branch_name` (default `qwen/<job>/<task>`), `pr_body` and
`acceptance.test_file`. A Git SHA in `base_ref` also requires `base_branch`
for apply. The run pins the resolved base commit for apply. A test file can be a
tracked, repo-relative path or an object such as
`{"source":"fixtures/search_test.dart","target":"test/search_test.dart"}`.
The source is relative to `specs/`, and is included in the recorded spec
digest. The target is added only to disposable worktrees.

## Central projects

Each project specifies `adapter`, `setup_commands`, `allowed_validation_commands`,
`dependency_paths`, `validation_loopback` and `gh_repo`. Commands are argv
arrays or shell-free strings. Rules match exact argv by default. A rule such as
`{"prefix":["flutter","test","--no-pub"]}` explicitly permits extra complete argv
elements. Prefer exact rules for acceptance commands whose flags alter execution.
Scope lists contain relative paths and must exclude secrets and private data.
The model sees the selected source scopes, while the host validator also gets
the declared dependencies. Dependency trees used in a managed snapshot must be
portable and fit the worker's existing snapshot limits.

A Virdim pure-Flutter configuration derived from the pilot:

```json
{
  "adapter": "flutter",
  "setup_commands": [],
  "allowed_validation_commands": [
    ["flutter", "test", "--no-pub", "--reporter", "expanded",
     "test/managed_handoff_benchmark/search_punctuation_test.dart"]
  ],
  "dependency_paths": ["lib", "pubspec.yaml", "pubspec.lock", ".pilot-deps"],
  "flutter_pure_dependencies": ["characters", "crypto", "path", "timezone", "unorm_dart"],
  "validation_loopback": true,
  "gh_repo": "ertugrulcetinkaya-ai/virdim"
}
```

Flutter runs `flutter pub get --offline`, vendors hosted Dart libraries and
makes paths relocatable for validation. The optional pure dependency list
projects the app pubspec for tests without native hooks or bundled app assets.
Resolved dependencies must match the pinned project lockfile.

An Inbox Automation configuration:

```json
{
  "adapter": "python-uv",
  "setup_commands": [],
  "allowed_validation_commands": [
    ["python", "-m", "unittest", "discover", "-s", "tests", "-p", "test_architecture.py"]
  ],
  "dependency_paths": ["tests", "pyproject.toml", "requirements.lock"],
  "uv_requirements": "requirements.lock",
  "validation_loopback": false,
  "gh_repo": "ertugrulcetinkaya-ai/inbox_automation"
}
```

Python uses `uv sync --frozen --offline` for uv projects and `uv venv` with
`uv pip sync --offline` for a repo with a requirements lock. Acceptance starts
with `uv run`. The Node adapter runs `npm ci --offline --no-audit` and uses
`npm run` for bare script names. It also accepts explicitly allowlisted
`npm`, `node` and `npx` commands. Package caches need to be available for setup.
