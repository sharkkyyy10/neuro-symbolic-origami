# Contributing

1. Install everything once: `bash scripts/setup.sh` (Node ≥ 22, Python ≥ 3.11, git, curl, bash).
2. Activate the hooks: `git config core.hooksPath scripts/hooks`.
3. Make a small, focused change with tests.
4. Run the quality gate: `bash scripts/check.sh`. It must pass before every commit.
5. Use Conventional Commits (`feat:`, `fix:`, `test:`, `docs:` …), imperative mood, subject ≤ 72 characters.

Every number in the README and on the site comes from a committed result file. If you change the
method, regenerate the results with the command recorded in their `generated_by` field.
