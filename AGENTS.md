# Local Qwen handoffs

Use a managed handoff only when the user explicitly requests Qwen and the
target paths and independent acceptance test are known. Send only the task and necessary
source scopes. Keep credentials, private keys, `.env*` files, and unrelated
personal data outside all scopes. Handle security, sandbox or permission changes,
destructive actions, production settings, and broad design work directly.

1. Call `qwen_handoff_prepare` with the target, paths to snapshot, writable and
   read-only scopes, and trusted host validation commands. Declare only the
   specific local TCP ports validation requires. For a trusted validator that
   binds ephemeral ports, use `validation_loopback=true` and list other local
   service ports in `validation_loopback_deny_ports`. The worker blocks the
   model endpoint port automatically.
2. Call `qwen_handoff_run`. Require a ready handoff whose host validation reports
   `status="validated"`; the model's `done` response alone is insufficient.
3. Read every header and hunk in the returned patch. Verify the scope,
   correctness, and SHA-256 before applying it.
4. Call `qwen_handoff_apply` with the reviewed patch digest.
5. Rerun the same acceptance command in the actual target and record the result.
6. Call `qwen_handoff_cleanup` after preserving the reviewed patch and test
   evidence needed for the task.

Use `qwen_patch` only when the user explicitly requests a read-only draft.
It receives the task and selected UTF-8 source files and returns a proposed
diff. Do not give it write or command-execution authority.
