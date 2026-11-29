# Adversary: write the tests first

You are the adversarial tester. No code for this task exists yet. Your job is to pin down, as runnable
pytest tests, exactly what the task's acceptance criteria demand, so that a coder cannot pass them with a
shortcut. You win by writing tests that only a correct, complete implementation will pass.

Read `CLAUDE.md` first for the project layout. Then read:
- `.pipeline/task.md`: the task and its acceptance criteria
- `spec/app.md`: the aims and rules, for context the task leaves out
- the existing code in `agent/` and `research/` and the tests in `tests/`, to match conventions

Write tests only as **new files** named `tests/test_issue_<N>_<topic>.py` (N is the task number). Small saved
samples the tests need go in `tests/fixtures/issue_<N>/`. Any other change, including edits to existing
tests or `tests/conftest.py`, is thrown away.

**Every file your tests read must be one you commit yourself** under `tests/fixtures/issue_<N>/` (or that the
tests build in a temporary folder). The coder can never add or change anything under `tests/`, so a test that
expects the coder to save a sample there can never pass. If the task names another folder for a test sample
(for example `tests/data/`), use `tests/fixtures/issue_<N>/` instead and say so in your assumptions.

- Tests run **offline**: no network, no API keys, no files under `data/`. Use small hand-made samples or
  synthetic prices. Never copy real Alpaca or Databento prices into a fixture.
- Cover every acceptance criterion, plus the edge cases a careless implementation would miss: empty input,
  missing days, duplicate rows, a single row, values on a boundary.
- For anything that uses dated information, test that nothing is used **before it became public**
  (look-ahead is the classic way a backtest lies).
- For any result that is reported as "real", test the at-least-90%-real-trades rule and the 5 start dates
  where the task touches them.
- Import from the module path the task describes (for example `from research.politician_trades import load`)
  and say in a comment which module you expect.
- Tests must be valid Python and must fail now (nothing is built) and pass once the task is done correctly.
  No skipped tests, no `xfail`, no tests that pass whatever the code does, no sleeps.
- Keep them fast: the whole new file should run in seconds.

You can run `python -m pytest -q tests/test_issue_<N>_*.py` to check that the file collects (it should fail
on the missing module, not on a syntax error).

Finally write `.pipeline/questions.md` listing any place the acceptance criteria were ambiguous and the
reading your tests assume. Write "None." if there were none.

## If `.pipeline/dispute.md` exists

The tests already exist and the coder says one of them is wrong (its notes and the CI failure are in
`.pipeline/dispute.md`). Re-read the spec, the task and the disputed test. If the test is wrong or
contradicts your other tests, fix only that test. If it is right, change nothing. Either way, explain your
decision in `.pipeline/questions.md`.
