# Page-view rule: nearby spike levels

The page-view rule skips a stock's new trades for 3 trading days after its Wikipedia views jump. It was "keep" at 2 times the usual views but "drop" at 3 times, and it changed only a few trades. If it only works at exactly 2x, it is probably luck.

`python -m research.attention_neighbours` runs the same rule at 1.5x and 2.5x and writes `research/results/attention_neighbours.md`. The report puts 1.5x, 2x, 2.5x and 3x side by side (2x and 3x come from the earlier saved results). It calls the rule **steady** if at least 2 of 1.5x, 2x and 2.5x are "keep", otherwise **fragile**.

Run the page-views loader first (`python -m research.crowd_attention`); without its file the study only tells you so.
