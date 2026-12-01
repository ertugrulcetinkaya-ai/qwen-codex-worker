# Qwen Codex Worker

This worker provides two intentionally separate modes:

* `qwen-patch` is the legacy read-only patch-artifact worker. It asks Qwen for a
  unified diff and validates that diff.
* `qwen-agent` is the v3 sandbox filesystem worker. It asks Qwen for one JSON
  action at a time and makes the validated filesystem state the artifact.

The MCP server exposes both modes. Prefer `qwen_agent` for small implementation
tasks in an isolated temporary checkout: Qwen reads and edits files through the
JSON action protocol, and the host runs required validation commands after each
successful file mutation and again before returning `status="validated"`. Its MCP entry point rejects sandbox roots that
are not children of the system temporary directory. `qwen_patch` remains useful
for read-only diff proposals when a caller specifically needs a patch artifact.

The `qwen_agent` action contract is shared by the model prompt, the endpoint JSON
schema, and host validation. It supports `read`, `grep`, `replace`, `write`,
`run`, and `done`; `run` accepts only caller-allowlisted commands. The agent is
prompted to plan a few steps, verify declared APIs and direct dependencies
before editing, test each edit before finishing, and reserve actions for repair
and completion. Failed compiler/test diagnostics remain in compact context after
older turns are dropped. Failed commands that changed writable files are rolled
back to their pre-command checkpoint. Repeated identical
actions produce a progress warning and stop early if the same result persists.
After 12 read/grep or failed `run` actions without a code mutation or passing
command, the agent asks the model to make progress; it stops after 22 such
actions. A mutation or passing command resets that discovery budget. The default
action limit remains 30.

Each sandbox is bound to the first sampling profile used for it. The worker
keeps this binding in private per-user state across worker restarts, and rejects
attempts to continue one sandbox with both thinking and non-thinking settings.
Use a new clean sandbox when changing profiles.

Use `qwen-agent --resume` with the same existing temporary sandbox and required
host validation commands after an interrupted run. The host reruns those checks
first; it returns validated immediately if the current files pass, or includes
the bounded failure output in the model context so Qwen can continue from the
partial files. Resume state stays in the sandbox; no conversation transcript is
written to the project.

The v3 agent never asks Qwen for a unified diff and never invokes `git apply`.

## Managed handoffs

`qwen_handoff_prepare`, `qwen_handoff_run`, `qwen_handoff_apply`, and
`qwen_handoff_cleanup` expose the same host operations as `qwen-handoff` JSON
stdin. The caller explicitly chooses the target and `snapshot_paths`: include
every source, existing local edit, untracked input, and acceptance test needed
by the task. Paths are target-relative; symlinks, `.git`, and sensitive path
components are rejected. The host snapshots the selected bytes and Git HEAD,
including uncommitted and untracked files. `write_paths` and `read_only` are
model scopes; `validation_commands`, `validation_read_paths`, and
`validation_output_paths` are the trusted host test contract. Every scope must
be covered by `snapshot_paths`. At least one final validation command is required.

Prepare returns a handoff ID and baseline ID. Run uses the existing sandbox
agent and, only after host validation passes, returns changed paths, the complete
patch path, and its SHA-256. Read and review that patch before a separate apply
request. Apply requires the reviewed SHA-256 and rejects a changed selected
target or changed HEAD, leaving the patch available. Reapplying is rejected.
The check is optimistic: unrelated programs that do not cooperate with the
handoff lock must not edit the target during the final check and application.
Resume uses the same host copy and original baseline; interruption keeps the
handoff for later resume. Cleanup explicitly removes only the host-owned handoff,
not the target. Empty-directory and directory-mode changes cannot be represented
by Git patches and are rejected. Changed files must have mode 0644 or 0755, the
permissions represented by Git patches; other modes are rejected before target
application. Selected snapshots are limited to 5,000
paths and 128 MB.

The validation sandbox defaults to no network. A trusted recipe can list
fixed localhost TCP ports in `validation_loopback_ports`. For validators that
bind ephemeral TCP ports, such as Flutter tests, set `validation_loopback=true`.
This lets host validation bind, accept, and connect over localhost TCP. The
`QWEN_BASE_URL` port is always denied. Add other local service ports to
`validation_loopback_deny_ports` as needed. Model-selected commands have no
network access. Flutter validation additionally gets
metadata-only access to the installed Flutter tool's public pub-cache
`pubspec.yaml` files, so it can recognize cached tool dependencies; source
content in that cache is not granted. [macOS sandbox reference](https://github.com/anthropics/sandbox-runtime/blob/main/src/sandbox/macos-sandbox-utils.ts)

The CLI accepts the operation and its arguments as a JSON object on stdin. For
example, prepare, then run in separate invocations:

```sh
printf '%s' '{"action":"prepare","target":"/absolute/project","task":"Fix the bug","write_paths":["src"],"read_only":["tests"],"snapshot_paths":["src","tests"],"validation_commands":["python -m unittest"],"validation_read_paths":["src","tests"],"validation_output_paths":[]}' | ./qwen-handoff
printf '%s' '{"action":"run","job_id":"HANDOFF_ID"}' | ./qwen-handoff
```

After reviewing the returned patch, use `{"action":"apply","job_id":"...",
"patch_sha256":"..."}`; cleanup uses `{"action":"cleanup","job_id":"..."}`.
MCP uses the equivalent `handoff_id` argument. `run` accepts `resume=true` after
interruption. Generated validation output directories are excluded from patches.

Before `qwen-patch` returns a unified diff, its validator checks every file
header against the canonical repository-relative files supplied by the caller.
Only same-file modifications are accepted. New files, deletions, renames,
cross-file targets, traversal, absolute paths, and quoted Git paths are
rejected; `NEED_FILES` keeps its separate relative-path contract. The worker
never applies the returned patch or mutates the repository.

Request documents are capped at 2,000,000 UTF-8 bytes and are read with a
bounded `limit+1` guard before JSON parsing. Task text, validation feedback,
test output, paths, commands, and model identifiers have separate byte and
character limits; list inputs also have cardinality limits. Oversized input is
rejected before a model or preflight request and is never silently truncated.
The combined model prompt is capped at 500,000 characters and 2,400,000
UTF-8 bytes. Repeated writable/read-only scopes and allowed commands are
deduplicated in execution order; repeated validation commands remain repeated
because they are an ordered host-validation contract.

The OpenAI-compatible endpoint is supplied through the existing `QWEN_BASE_URL`
worker configuration. The worker does not contain a default private endpoint;
configure `QWEN_BASE_URL` with a loopback `http://` or `https://` endpoint before
starting a task. Remote endpoints, URL credentials, query strings, fragments,
and proxy environment variables are not supported; model traffic is direct to
the validated loopback endpoint.

For oMLX, `QWEN_MODEL` selects the model identifier returned by `/v1/models`.
The default is `Qwen3.8-Flash-Next-oQ4e-mtp`. It requires:

- oMLX.app 0.7.0 (build 2987) or newer. Run `which omlx` to verify which
  installation your shell uses. Homebrew oMLX 0.6.3rc2 lacks Qwen4-Exp PLE SSD support.
- `qwen4_ple_ssd_offload=true` in the Flash-Next model settings.
- `iogpu.wired_limit_mb >= 86016`. Check it with `sysctl iogpu.wired_limit_mb`.
  mmap mode needs about 78.0 GB, which exceeds the 77.76 GB macOS default limit.

To use the fallback model, set `QWEN_MODEL=Qwen3.8-27B-oQ8e-mtp` in the worker
environment.

An HTTP 507 from `/v1/chat/completions` includes a model-specific diagnostic.
For Flash-Next it lists the requirements above. For other models it suggests
checking the oMLX memory ceiling or using a smaller model.

The worker reads `auth.api_key` from `~/.omlx/settings.json` at startup, requires
that file to be owned by the current user and inaccessible to group/other users,
and sends it only as an in-memory Bearer header to `/v1/models` and
`/v1/chat/completions`. It never writes the key to Codex configuration, source,
or diagnostics. `QWEN_OMLX_SETTINGS_PATH` is available for isolated tests; normal
use should leave it unset so the standard oMLX settings file is used.

The dedicated virtual environment is `.venv`. Codex launches the server with:

```text
.venv/bin/python
qwen_worker_server.py
```

The `qwen-patch` executable exposes the same worker through strict JSON on stdin:

```sh
echo '{"task":"Change alpha to beta","repo_root":"/tmp/example","files":["example.txt"]}' \
  | qwen-patch
```

It also accepts `--request-file /path/to/request.json`. Successful output is only the worker's
final response on stdout, with a terminal newline added when required for a valid text diff.
Invalid requests and worker failures produce a diagnostic on stderr and a nonzero exit status.

Patch generation uses a mechanical non-thinking profile by default, including a 4096-token output
guard. Both generation paths enforce a client-side bounded SSE transport: at most 2,000,000 raw
stream bytes, 10,000 SSE event blocks, 256,000 bytes per event, and 300 seconds from request start
through headers, retries, and stream completion. Patch final content is capped at 512,000 characters
and 2,000,000 UTF-8 bytes; agent final action text is capped at 20,000 characters and 80,000 bytes.
Hidden reasoning is never returned and is capped at 200,000 characters and 800,000 bytes. Non-2xx
streaming error bodies are read only up to 4,096 bytes. Any limit, malformed stream, deadline, or
mid-stream failure fails the generation closed without returning partial output; only connection
failures explicitly approved by the operation policy are retried. The parser accepts blank lines, CRLF, comments/heartbeats,
and multiple `data:` fields, and treats `[DONE]` as terminal. Set `QWEN_DEBUG=1` to emit bounded
generation telemetry on stderr while keeping stdout diff-only.

Preflight model discovery is an idempotent GET and may retry bounded transient transport failures.
Generation is a POST: only failures known to occur before the request can reach the model server
(`ConnectTimeout` and `PoolTimeout`) may retry, within the same 300-second invocation deadline.
Generation requests are never retried after an ambiguous send/read failure, HTTP response, stream
failure, or client-enforced limit, so a server-side inference cannot be duplicated by transport
recovery.

## Register the same checkout in both clients

Replace `/absolute/path/to/qwen-codex-worker` below with the same checkout in
both registrations. Configure `QWEN_BASE_URL` in the server environment with a
loopback endpoint; do not put API keys in client configuration. The server
reads the key from its private settings file as described above.

For Codex, add the following to its MCP configuration (timeouts are seconds):

```toml
[mcp_servers.qwen_worker]
command = "/absolute/path/to/qwen-codex-worker/.venv/bin/python"
args = ["/absolute/path/to/qwen-codex-worker/qwen_worker_server.py"]
startup_timeout_sec = 30
tool_timeout_sec = 600
env = { QWEN_BASE_URL = "http://127.0.0.1:11234/v1" }
```

For Claude Code, register the same absolute paths in the target project:

```sh
claude mcp add --scope local --transport stdio qwen_worker \
  -e QWEN_BASE_URL=http://127.0.0.1:11234/v1 -- \
  /absolute/path/to/qwen-codex-worker/.venv/bin/python \
  /absolute/path/to/qwen-codex-worker/qwen_worker_server.py
MCP_TIMEOUT=30000 MCP_TOOL_TIMEOUT=600000 claude
```

Claude's timeout environment variables are milliseconds and apply to the
Claude process. Project-scoped `.mcp.json` can instead specify a per-server
`timeout` in milliseconds. See [Codex configuration](https://learn.chatgpt.com/docs/config-file/config-reference)
and [Claude MCP configuration](https://code.claude.com/docs/en/mcp).

Start both clients in the target project. Codex reads its applicable `AGENTS.md`
instructions; Claude uses applicable `CLAUDE.md` instructions according to its
settings, so explicitly direct Claude to read the target's `AGENTS.md` if those
rules must also apply. The repository's Qwen skill is an explicitly invoked
read-only patch workflow; project `AGENTS.md` separately defines automatic
delegation for this repository and the conditions for using `qwen_agent`.

### Check source and schema before a pilot

From this checkout run:

```sh
.venv/bin/python check_mcp_identity.py
# To test a particular client registration's actual command and arguments:
.venv/bin/python check_mcp_identity.py -- /absolute/path/to/python /absolute/path/to/qwen_worker_server.py
```

The check starts a fresh stdio process, lists its complete tool schemas, reads
its `qwen://server/identity` startup source hashes, compares them and its schema
with a fresh process from this checkout, and prints checkout HEAD plus whether
those source files are dirty. `source_matches_checkout` and
`schema_matches_checkout` must both be true; a dirty checkout is identified by its
hashes, not HEAD alone. Compare the printed `qwen_agent` schema with the tool
catalog actually visible in each client and restart or re-register a client if
they differ. The command tests a new process, not a previously running process;
query that process's identity resource as well when the client supports it.
The resource is an operational fingerprint, not a cryptographic attestation.

On 2026-11-30, the checkout schema has `post_edit_commands` and no `task_id` input;
the already attached Codex session still advertised `task_id` and lacked
`post_edit_commands`. Those catalogs differ; this does not identify the other
server's installation. A fresh Claude Code session reported both tools and the
matching field distinction. A fresh Codex CLI session reported both tools, but
its exposed catalog summary did not show the argument schema, so that client's
field-level match remains unverified. Refresh and compare before using it for a pilot.

The current checkout also exposes `qwen_agent_status` and the
`job_timeout_seconds` input; the identity check requires both. `task_id` is an
output generated for each invocation, rather than a caller-supplied input.

The `qwen-patch` executable exposes the same worker through strict JSON on stdin:

```sh
echo '{"task":"Change alpha to beta","repo_root":"/tmp/example","files":["example.txt"]}' \
  | qwen-patch
```

It also accepts `--request-file /path/to/request.json`. Successful output is only the worker's
final response on stdout, with a terminal newline added when required for a valid text diff.
Invalid requests and worker failures produce a diagnostic on stderr and a nonzero exit status.

Patch generation uses a mechanical non-thinking profile by default, including a 4096-token output
guard. Both generation paths enforce a client-side bounded SSE transport: at most 2,000,000 raw
stream bytes, 10,000 SSE event blocks, 256,000 bytes per event, and 300 seconds from request start
through headers, retries, and stream completion. Patch final content is capped at 512,000 characters
and 2,000,000 UTF-8 bytes; agent final action text is capped at 20,000 characters and 80,000 bytes.
Hidden reasoning is never returned and is capped at 200,000 characters and 800,000 bytes. Non-2xx
streaming error bodies are read only up to 4,096 bytes. Any limit, malformed stream, deadline, or
mid-stream failure fails the generation closed without returning partial output; only connection
failures explicitly approved by the operation policy are retried. The parser accepts blank lines, CRLF, comments/heartbeats,
and multiple `data:` fields, and treats `[DONE]` as terminal. Set `QWEN_DEBUG=1` to emit bounded
generation telemetry on stderr while keeping stdout diff-only.

Preflight model discovery is an idempotent GET and may retry bounded transient transport failures.
Generation is a POST: only failures known to occur before the request can reach the model server
(`ConnectTimeout` and `PoolTimeout`) may retry, within the same 300-second invocation deadline.
Generation requests are never retried after an ambiguous send/read failure, HTTP response, stream
failure, or client-enforced limit, so a server-side inference cannot be duplicated by transport
recovery.

## v3 sandbox agent

Run the agent with an explicit disposable sandbox and writable allowlist:

```sh
qwen-agent \
  --sandbox /tmp/qwen-agent/weather-tracker/WT-001 \
  --allow mobile/App.tsx \
  --allow mobile/src/components/LocationControls.tsx \
  --validation-command "python -m unittest" \
  --task-file /tmp/qwen-agent/weather-tracker/WT-001/task.txt
```

`--task-file` reads bounded UTF-8 task text without shell interpolation. The
short `--task` form remains available for small tasks; JSON stdin and
`--request-file` remain available for orchestrators.

The model can use the deterministic actions `read`, `grep`, `replace`, `write`,
`run`, and `done`. Paths are sandbox-relative. Reads and writes are bounded,
symlink-checked, and allowlist-enforced; replacements require an exact match.
Commands are disabled unless explicitly allowlisted with `--allow-command`, and
the worker rejects network commands, package installation, git commit/push, and
destructive git operations.

`grep` is a bounded observation: it scans at most 500 files, returns at most 100
matches, and caps matching output at 20,000 characters and 80,000 UTF-8 bytes.
Each response reports `files_scanned`, `files_skipped`, `truncated`, and a
deterministic `truncation_reason`; binary, invalid-UTF-8, and oversized files
are skipped and reported. Directory traversal is sorted. A `grep` never counts
as a full read. Rewriting an existing non-empty file requires an explicit,
complete `read` whose raw-byte SHA-256 still matches at write time. Any
successful `replace` or `write` invalidates that proof, so the file must be
read again before a later full overwrite. When a `replace` target is missing,
the next action is constrained to reread that exact file before another edit.
Targeted line reads can inspect large text files without granting full-file
write authorization. `grep` accepts files up to 4 MB and caps each search at
16 MB of file data.

The JSON stdin form supports repair in the same existing sandbox:

```json
{
  "task": "Fix the current validation failure in the existing sandbox.",
  "sandbox": "/tmp/qwen-agent/weather-tracker/WT-001",
  "allow": ["mobile/App.tsx"],
  "allowed_commands": ["python -m unittest"],
  "validation_commands": ["python -m unittest"],
  "post_edit_commands": ["python -m compileall -q src"],
  "validation_read_paths": ["src", "tests"],
  "validation_output_paths": [".dart_tool", "build"],
  "validation_failure": "TypeScript reports an unused import.",
  "max_actions": 30
}
```

`validation_commands` is an explicit host-validation contract and is independent
of `allowed_commands`. A command listed only in `validation_commands` (or only
with `--validation-command` in flag mode) can be run by the host, not by the
model. Existing requests listing the same command in both lists remain valid:
the model may run it with model permissions, and the host runs it with validation
permissions. Both paths use the command parser and sandbox.
The host runs the configured
validators once before contacting Qwen so it can distinguish a test failure
from a validator launch or sandbox failure. A launch failure returns
`status="infrastructure_error"` before any model call and permanently blocks
that sandbox task without consuming a repair. A preflight test failure is sent
as bounded context to Qwen.

Validation commands are passed as explicit argv arrays and must start a direct
executable. Package-manager wrappers (`npm`, `npx`, `yarn`, `pnpm`, `bun`),
shell wrappers, and `node_modules/.bin` shims are rejected for host validation.
On macOS, call the resolved Node executable with the real JavaScript entry
files, for example:

```text
/opt/homebrew/bin/node mobile/node_modules/typescript/lib/tsc.js --noEmit -p mobile/tsconfig.json
/opt/homebrew/bin/node mobile/node_modules/jest-cli/bin/jest.js --runInBand --config mobile/jest.config.js
```

When the model says `done`,
that means only that it has finished editing. With no required validation
commands the result is `status="done", validated=false`. With required
commands, the host runs them sequentially after `done`; only when all return
zero does the result become `status="validated", validated=true`. A failed
test or compiler failure is returned to the model as bounded feedback, with at
most three code repair rounds after the initial check. The repair budget is
stored atomically in private, host-owned state and follows the host-issued
`task_id` bound to a sandbox identity across separate tool calls and process
restarts. Reusing the same sandbox without an ID resumes the same identity;
supplying a different or unknown ID is rejected. Concurrent continuations
share the same three-repair limit. Command-launch and
sandbox failures are reported as `status="infrastructure_error"` and stop
without requesting a code repair. A subsequent `done` after any successful
`replace` or `write` mutation runs the required validation again; model-selected
`run` results are never treated as proof of completion.
If the configured Qwen endpoint is unavailable, the worker returns
`status="infrastructure_error"`, refunds any repair reservation for which no
model response was received, and blocks further calls for that task ID.

Each job has a 900-second default wall-clock budget. Override it with MCP or
JSON `job_timeout_seconds`, or CLI `--job-timeout-seconds`; the accepted range
is greater than zero and at most 3600 seconds. A timed-out result has
`status="timed_out"`, `task_id`, `last_stage`, and `resumable`. Normal results
also include those three fields. Cancellation uses the MCP cancellation
protocol; after cancellation, `qwen_agent_status` can report the latest job's
ID, status, last stage and resumability from the same server process. Status is
in memory, not a durable cross-process job record. `resumable` means a final
validation contract was configured and cleanup did not report a failure;
resume still requires the caller to provide the sandbox and validation commands.
The timeout triggers cancellation and waits for subprocess termination and any
rollback, so cleanup can extend the elapsed time beyond the budget. A nonblocking
lock on the sandbox directory rejects concurrent jobs from separate processes;
the lock is held until cleanup finishes and is released on process exit.

`post_edit_commands` selects optional host checks after each successful mutation;
they use the same parser and host sandbox as final checks, but cannot establish
final acceptance. Omit the field (or use `null` in MCP) to preserve the legacy
behavior of running `validation_commands` after every mutation. Set it to `[]`
to skip intermediate checks, or supply a separate list of quick commands. In
flag mode use repeatable `--post-edit-command "..."` or
`--no-post-edit-validation`; omitting both preserves the legacy default. A
nonempty intermediate list requires nonempty final `validation_commands`.
Final checks always run on the last file state when the model finishes. An
empty final list never yields `validated`; an ordinary validation-free CLI run
continues to return `status="done", validated=false`, while `--resume` requires
at least one final command. A successful model-selected command cannot clear a
failed host check or the record of an edit that failed an intermediate check.

When execution stops before validation succeeds, the profile adapter returns a
structured result with `validated=false` and a failure `status` (`action_limit`,
`host_validation_failed`, `infrastructure_error`, or `failed`) instead of
dropping the run metrics as an exception. `failure_kind`,
`host_validation_status`, and the last validation record distinguish an
exhausted action budget, a test failure, and an infrastructure failure. The last
record includes the command, working directory, return code, and failure
classification. Bounded stdout/stderr are sent as repair feedback but omitted
from the returned summary. `host_validation_status` describes the latest host
run; `validated` is the final completion gate. The result also reports `model_calls`,
prompt/completion token totals,
elapsed time, file edit actions, validation repair rounds, and configured
action-budget usage. Reasoning tokens and token totals remain `null` when the
host did not receive complete usage data for every model call.
`status="validated", validated=true` is the only status that certifies
completion after all required host commands passed.

Commands use the macOS `sandbox-exec` backend fail-closed when it is available.
Model-selected `run` commands can read only the declared readable scopes and
trusted runtime paths, write only declared writable scopes, have network access
denied, cannot access `.env*` or configured secret basenames, and receive a
per-invocation scratch directory for temporary state. Host validation commands
use the same parser and the host's `validation_commands` list. When `validation_read_paths` is
provided, they can read only those paths; otherwise, they use the model's
declared readable scopes (`allow` and `read_only`). They write only to the
explicitly declared `validation_output_paths` directories for generated build
state and also use a per-invocation scratch directory. Supplied validation read
paths must already exist. Output directories must not overlap declared source
scopes, and neither path list expands the model's writable allowlist. Network access remains denied, `.env*`
and configured secret basenames remain inaccessible, and scratch state is
removed after each invocation. Command-created changes inside model-writable
project scopes are recorded and rolled back when a command fails.

On macOS, host validation may read and execute from the active Apple developer
toolchain after the host resolves it and confirms it is Command Line Tools or an
Xcode developer directory under Applications. When a host validation command
resolves to an installed Flutter SDK, it may also write to that SDK's existing
`bin/cache` directory so Flutter can update its stamp files. This SDK access is
limited to host validation; model-selected commands do not receive it. If a
Flutter command reports a denied SDK-cache write, the worker treats it as a
failure even when Flutter exits with status zero. The
validation process receives the resolved Apple toolchain as DEVELOPER_DIR;
network denial, declared project read scopes, and scratch-only writes remain in
force outside the explicitly declared generated output paths and Flutter SDK
cache.

Agent model context is deterministic and character-bounded: it keeps the stable
task/scopes context, metadata-only filesystem state, and at most six recent
interactions within a 200,000-character budget that also reserves 16,384
characters for output (four characters per configured output token). This is a
conservative character allowance, not an exact model-token count. Pinned-read
headers and mandatory repair instructions count toward the same budget; older
context is discarded when necessary, or an explicit budget error is returned
if required content cannot fit. Repeated complete reads
reuse exact content when its path and SHA-256 still match. A complete large-file
read may stay pinned outside the rolling conversation window until a successful
mutation, subject to the budget; omitted, partial or changed reads are fetched again. Authorization state remains
host-side in the sandbox agent.

If oMLX rejects a generation with `prefill_memory_exceeded`, the worker retries
once with a 2,048-token output cap. It keeps the selected model and server memory
settings unchanged, and reports request attempts and the retry count.

Successful agent output is a concise JSON status document containing action,
file-change, completion, validation, model-call, prompt-token, completion-token,
total-token, repeated-action, protocol-error, response-parse-error, and elapsed-time
metrics, including generation request attempts and prefill retries. Token fields
are `null` when any model response omits that usage field; partial totals are not
reported as complete.
`first_token_ms` measures from the beginning of the first generation request,
including response setup and any request retry. `reasoning_tokens` is `null`
unless every model response reports a valid reasoning-token count; absent usage
is never treated as zero. Profile selection is passed explicitly through the
agent to each request, including after resume.
Stage diagnostics and failure telemetry go to stderr without printing source
contents, prompts, task text, validation stdout/stderr, or credentials. The
worker performs a bounded `/v1/models` preflight before model calls and reports
endpoint, model, parser, validation, and execution failures by stage. Git can
create a final diff from the sandbox after local validation.

## Development and CI

The project targets the developer-supported Python 3.11 line. Runtime
dependencies are declared only in `pyproject.toml`; `uv.lock` records the exact
resolved versions. The repository is script-style and is not packaged for PyPI.

Set up the locked development environment and run the local gates with:

```sh
uv sync --frozen --group dev
uv run ruff check .
uv run mypy
uv run python -m unittest discover -v
uv run python -m compileall -q qwen_agent.py qwen_agent_cli.py qwen_input_limits.py qwen_patch_cli.py qwen_worker_server.py test_qwen_agent.py test_qwen_patch_cli.py test_qwen_worker_server.py
uv run pip-audit
```

When a dependency declaration changes, regenerate and verify the lockfile with
`uv lock`, then use `uv lock --check` in CI. CI never updates or commits the
lockfile. Pushes and pull requests run the same locked quality and security
gates; the macOS job additionally runs the real `sandbox-exec` integration
tests and fails closed if that backend is unavailable.
