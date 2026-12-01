---
name: qwen-implementation-worker
description: Use when the user asks for the local Qwen worker or a Qwen first-pass implementation. Run managed handoffs for implementation and use qwen_patch for explicitly requested read-only drafts.
---

Codex owns task scoping, patch review, application, and target acceptance.
Follow the repository's AGENTS.md for eligible tasks and path restrictions.

1. Call `qwen_handoff_prepare` with the target, narrow snapshot and write
   scopes, read-only context, and independent validation recipe.
2. Call `qwen_handoff_run` and inspect the host validation status. Continue
   only with a ready handoff and an observed `validated` result.
3. Inspect every patch header and hunk. Confirm the patch stays within the
   authorized paths and verify the reported SHA-256.
4. Apply with `qwen_handoff_apply` using the reviewed digest.
5. Run the acceptance test in the target and report its actual result.
6. Preserve the necessary evidence, then call `qwen_handoff_cleanup`.

For an explicitly requested read-only draft, call `qwen_patch` with the task
and only the needed source paths. Review the returned diff as untrusted text.
