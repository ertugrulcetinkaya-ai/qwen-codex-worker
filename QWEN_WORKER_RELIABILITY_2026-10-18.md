# Qwen Worker reliability report — 2026-10-18

## Outcome

The old `qwen_patch` path produced **0 usable patches from 11 calls**. The JSON-action `qwen_agent` path then completed **10 of 10 independent coding tasks** on the configured `Qwen3.8-Flash-Next-oQ4e-mtp` model. Each task used one worker invocation, no Luna-authored task code, one successful host validation round, and zero validation failures. Across the benchmark Qwen made 40 model calls and consumed 31,571 prompt + 1,554 completion = **33,125 tokens**. Harness-measured worker wall time totaled **80.726 seconds** (8.073 seconds per task on average); the agent's own `elapsed_ms` fields summed to 78.178 seconds.

This measures small, synthetic Python tasks with a fixed test suite. It is evidence for this task class and this local model/runtime; it is not a general reliability guarantee or a direct retest of the Virdim changes.

## Previous 11 failed calls

The records are from the 2026-10-18 Virdim session. Historical token counts were not included in the tool output, so they cannot be reconstructed. The 11 calls took about 131.90 seconds in aggregate.

| # | Work item | Recorded failure | Time |
|---:|---|---|---:|
| 1 | B02 dark theme | `GENERATION_INVALID_OUTPUT: truncated hunk` | 26.98 s |
| 2 | B02 dark theme | `NEED_FILES` requested `test/features/app_system_theme_test.dart`, already supplied | 6.45 s |
| 3 | B02 dark theme | `GENERATION_INVALID_OUTPUT: truncated hunk` | 7.64 s |
| 4 | B03 Delâil search | `NEED_FILES: lib/core/services/offline_search_index.dart` | 23.07 s |
| 5 | B03 Delâil search | `NEED_FILES: lib/core/data/risale_catalog.dart` | 29.51 s |
| 6 | B03 Delâil search | oMLX `prefill_memory_exceeded`: predicted ~73.68 GB against a 73.62 GB dynamic ceiling | 0.215 s |
| 7 | B01 M3.34/M3.33 | oMLX `prefill_memory_exceeded`: ~73.77 GB against 73.62 GB | 0.216 s |
| 8 | B01 M3.34/M3.33 | oMLX `prefill_memory_exceeded`: ~73.76 GB against 73.62 GB | 0.219 s |
| 9 | B02 Arabic visual fix | `GENERATION_INVALID_OUTPUT: truncated hunk` | 13.88 s |
| 10 | B02 Arabic visual fix | `GENERATION_INVALID_OUTPUT: truncated hunk` | 11.12 s |
| 11 | B02 Arabic visual fix | `GENERATION_INVALID_OUTPUT: PATCH_RENAME_NOT_ALLOWED` | 12.60 s |

### Root causes

- **Truncated hunks (4 calls).** The patch validator found that the hunk header's declared old/new line counts did not match the body it received. The saved records do not establish that the model hit its token limit, so attributing these failures specifically to output truncation would be speculation. The validator now reports expected and observed counts to make the next incident diagnosable.
- **`NEED_FILES` (3 calls).** Patch mode only receives caller-selected files and has no scoped read/grep discovery step. Two requests were for additional dependencies; one repeated a test file already supplied. The validator now identifies a repeated supplied path explicitly. The JSON agent avoids this workflow trap by discovering content through scoped `read`/`grep` actions, without asking for a unified diff.
- **Memory guard (3 calls).** These were pre-generation oMLX rejections: predicted prompt memory exceeded the then-current dynamic guard by roughly 0.05–0.15 GB. They were not patch parsing failures. The configured 78 GiB ceiling was left unchanged; no memory increase was made.
- **`PATCH_RENAME_NOT_ALLOWED` (1 call).** The patch safety validator rejected a rename-form output. The original generated diff was not retained, so the record cannot distinguish Git rename metadata from mismatched old/new patch targets. Validation now reports path mismatch separately from actual Git rename metadata.

## Protocol assessment and change

The existing `qwen_agent` protocol asks Qwen for one JSON action at a time (`read`, `grep`, `replace`, `write`, `run`, or `done`). Host code validates each action and enforces file scopes. The MCP entry point now exposes this route for bounded coding tasks in an existing child directory of the system temporary directory. Required validation commands must be explicitly allowlisted and are run by the host in the command sandbox; `done` alone is not success, and only a passing host validation returns `status="validated"`. The model does not create a diff, and Git can produce a diff from the resulting sandbox afterward.

This reduces dependence on model-generated unified diff syntax and lets the model inspect only task-relevant files as needed. `qwen_patch` remains available for callers that need a read-only patch proposal. The direct-edit MCP tool is annotated as write-capable and refuses the repository root or a path outside a local temporary directory.

The agent result now reports model name, model-call count, elapsed time, and prompt/completion/total token usage. A token total is `null` unless every model response supplied that usage field. Validation failure counts remain cumulative even when the agent repairs the code and later passes validation.

## Flash-Next task results

`Attempts` counts worker invocations; `model calls` counts JSON action turns within that invocation. Every task started with a failing `NotImplementedError` stub, allowed Qwen to edit only `solution.py`, and required host-run `python -m unittest -q` validation. Tests were read-only. All initial baselines failed, all final host validations passed, and none required an external retry or Luna code change.

The benchmark drove the real local model through `qwen_agent_cli`, which uses the same JSON-action and sandbox runner. The new MCP wrapper is covered by unit tests; because the current MCP process was already running its previous registration, it must be restarted/reconnected before `qwen_agent` appears in the host's tool list.

| Task | Passed unaided | Attempts | Model calls | Prompt tokens | Completion tokens | Total tokens | Time | Failure / validation |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Normalize whitespace | Yes | 1 | 5 | 4,102 | 135 | 4,237 | 15.941 s | None; 1 validation round, 0 failures |
| Unique values in order | Yes | 1 | 3 | 2,054 | 112 | 2,166 | 5.175 s | None; 1 validation round, 0 failures |
| Clamp to bounds | Yes | 1 | 4 | 3,031 | 139 | 3,170 | 7.012 s | None; 1 validation round, 0 failures |
| Rotate list left | Yes | 1 | 6 | 5,893 | 212 | 6,105 | 11.449 s | None; 1 validation round, 0 failures |
| Median | Yes | 1 | 4 | 3,103 | 183 | 3,286 | 7.878 s | None; 1 validation round, 0 failures |
| Format duration | Yes | 1 | 4 | 3,127 | 191 | 3,318 | 7.918 s | None; 1 validation round, 0 failures |
| Palindrome | Yes | 1 | 3 | 2,065 | 119 | 2,184 | 5.267 s | None; 1 validation round, 0 failures |
| Merge sorted lists | Yes | 1 | 4 | 3,156 | 211 | 3,367 | 8.134 s | None; 1 validation round, 0 failures |
| Safe divide | Yes | 1 | 4 | 2,969 | 120 | 3,089 | 6.551 s | None; 1 validation round, 0 failures |
| Anagram check | Yes | 1 | 3 | 2,071 | 132 | 2,203 | 5.401 s | None; 1 validation round, 0 failures |
| **Total** | **10 / 10** | **10** | **40** | **31,571** | **1,554** | **33,125** | **80.726 s** | **0 failed tasks** |

## Verification

- Full unittest suite: **241 passed** (235 tests present before this change + 6 regression tests).
- macOS command-sandbox integration suite: **22 passed** separately.
- Ruff, mypy, compileall, `uv lock --check`, `pip-audit`, and `git diff --check`: passed. `pip-audit` reported no known vulnerabilities.

No Virdim source or user data was changed. The oMLX memory ceiling was not changed. No commit, push, or merge was made.
