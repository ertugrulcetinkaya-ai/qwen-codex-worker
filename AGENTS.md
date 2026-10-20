# Local Qwen delegation

For a small, bounded coding change in this repository, automatically use the
`qwen_patch` MCP tool to draft a patch when the relevant files are known and the
change fits within a few existing files. Send only the task and the selected
source files. The tool returns a diff and does not apply it; inspect every file
header and hunk, apply only an acceptable patch, then run the requested checks
and report their actual results.

Do not delegate credential handling, authentication changes, sandbox policy,
security fixes, production oMLX settings, destructive changes, or broad design
work to the local model. Never include secrets, `.env*` files, private keys,
credentials, or unrelated personal data in a worker request. Do not ask the
worker to run shell commands or modify files outside the supplied file list.

The MCP connection exposes `qwen_patch` and `qwen_agent`. Prefer `qwen_agent` for
small coding tasks that need read/grep discovery or host-run validation; its MCP
entry point accepts only a child directory of the system temporary root. Use a
disposable checkout, narrow writable scopes, explicit read-only scopes, an exact
command allowlist, and required validation commands. Never treat a model's
`done` response as validation evidence; only `status="validated"` means the
host validation commands passed.
