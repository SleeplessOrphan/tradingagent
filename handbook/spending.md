# What the AI has cost

Run `python -m research.spending` to get `research/results/spending.md`: one row per month (spent, limit, share used, AI calls), then the latest month by company and by job, largest first.

It reads `scores/ai_spend.json` and takes the limits from `agent/config.py` (November 2026 has a raised $50 limit; other months use $25). It covers the improvement loop and live AI judges, not the coding pipeline.
