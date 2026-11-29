# Changelog

Every change made by the auto coding pipeline adds a line here, in plain English.

## Unreleased

- Pipeline: if the reviewer crashes before it starts (nothing spent, no verdict), the review now runs again
  (at most twice per commit) instead of sending the task back to the coder as if the code were wrong.
- Added the project spec (`spec/app.md`), the progress page (`spec/progress.md`), the pipeline settings
  (`models.yaml`) and a one-page project map for AI agents (`CLAUDE.md`).
