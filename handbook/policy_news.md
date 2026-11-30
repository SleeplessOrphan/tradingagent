# Tariff and chip announcements (Federal Register)

The Federal Register is the US government's official daily journal. Every presidential order, new rule and
official notice is printed there, for free, with the date it was printed (its publication date). Tariff and chip
export announcements can move NVDA and the whole market, so this is a cheap, reliable record of them.

- `research/policy_news.py` downloads every document since January 2018 whose title or summary mentions one of
  the search words in `SEARCH_WORDS` at the top of the file.
- **topic** is `tariff` (tariff, duty, Section 232, Section 301) or `chips` (semiconductor, export controls,
  advanced computing). A document that mentions both is one row with topic `tariff+chips`.
- Orders are often signed a few days before they are printed. A study must use `known_by(table, day)`, which
  goes by the **publication date** only, so it never sees an announcement before it was public.
- Run `python -m research.policy_news` to save `research/results/policy_news.csv` and a plain-English
  `policy_news.md` with the number of announcements per topic per quarter since 2024. If the website cannot be
  reached, the `.md` says so and any earlier CSV is kept.
- Words like "duty" catch many routine trade notices (for example anti-dumping duty orders), so the tariff count is
  large. A later study decides which kinds of documents matter.
