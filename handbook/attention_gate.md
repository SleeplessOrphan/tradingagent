# The page-view rule through the official promotion check

**What it is.** The page-view rule says: when a stock's Wikipedia page views jump to 2 times the usual level, skip
that stock's new trades for the next 3 trading days. It has kept winning in our research tests, but only the
official promotion check can say whether it should become the champion.

**What the study does.** `research/attention_gate.py` takes the current champion's model file (read only) and adds
a small piece on top: on those 3 days the model says "coin flip", so no trade opens. The spike dates are written
into the file, because candidate models may not read files. It then runs the same promotion check the improvement
loop uses (`research/gate_check.py`): real option prices, at least 90% of trades real-priced, wins from 3 of 5
start dates, and the last 6 months must hold.

**Nothing is promoted.** Promoting is Kirsten's decision.

**Why a rule failed.** The summary gives the real reason: too few start dates passed (it says how many passed and
how many were needed), the average lead over the champion was too small (it says the lead and the margin needed, in
points), or both. The report also says which champion the rule was checked against, and whether that is still
today's champion.

**Run it** (needs the page-views table from `python -m research.crowd_attention`):

    python -m research.attention_gate

Add `--build-only` to only write the candidate file, without the check.

**What you get** in `research/results/`: `attention_gate_candidate.py` (the candidate, readable),
`attention_gate.md` (the report: a two-sentence summary, then one row per start date), and
`gate_check_attention_gate_candidate.json` (the full numbers).
