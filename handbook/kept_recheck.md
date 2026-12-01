# Re-checking the four kept rules

Four signal rules were marked "keep": pausing new trades after a Wikipedia page-view spike (at 1.5x, 2x and 2.5x the usual views) and pausing around a stock's earnings report. Each was measured against an older champion, so this study runs them again against today's champion.

Run it with `python -m research.kept_recheck`. It saves each result under the same name as before, so the signal verdicts page shows them as tested against today's champion.

The report is `research/results/kept_recheck.md`. It starts with a two-sentence summary, then has one row per rule: old verdict and champion, new verdict and champion, start dates won (out of 5) and the average change in return. The report is saved after every rule. If a rule fails, or its input table is missing, the report says so in a plain sentence, the old result file stays as it was, and the other rules still run.
