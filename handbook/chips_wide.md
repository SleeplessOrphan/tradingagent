# Chips rule check from every start day

The chips rule skips new chip-maker trades for 2 trading days after a chip export announcement is published. It only
changed a few trades, so a good result could be luck. `python -m research.chips_wide` trades the champion with and
without the rule from every trading day between 28 December 2023 and 29 January 2024, and again over only the last
6 months.

It writes `research/results/chips_wide.json` (saved after every start day) and `chips_wide.md`. The verdict is
"still keep" if the rule won from at least 60% of counted start days, its average was higher and the last 6 months were
not worse; "drop" if it won from fewer than half; otherwise "needs more data". A start day with under 90% real-priced
trades is marked "estimated" and not counted. If the announcements table is missing, run
`python -m research.policy_news` first.
