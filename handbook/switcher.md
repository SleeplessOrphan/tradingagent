# The Switcher (gap-filling)

Page: `docs/switcher.html` on the dashboard site (link at the top of the Magic 8 Ball section). Built by
`agent/switcher.py` every time the dashboard is rebuilt. Research and display only: nothing here trades.

## What it does

1. **Pick a base.** Any version (v9, v11, v12, v13, v14). The champion is the default and its line is always fresh.
2. **Pick growth candidates.** Any of the crazy ideas (or older versions, or cash). A filter shows only the ones that
   did well in falling, flat, slowly rising or jumpy markets.
3. **Find the gaps.** For each day the page looks at the base's own change over a window around that day and calls
   it falling, flat, slowly rising or rising. Runs of the ticked kinds are the gaps. All the settings can be changed.
4. **Fill the gaps, three ways:**
   - *Best with hindsight*: each gap goes to whichever ticked candidate made the most there. The prize, not tradable.
   - *Same-day rule*: switch in when the base's own result over the last window of days drops below a level, back
     when it climbs above another level. Uses only what was known at each close. "Race" picks the ticked candidate
     that did best over the same window.
   - *My own dates*: tap the chart to drop switch pointers, drag them or type dates, and pick who takes over at each.
5. **Show the switch dates** in a table under the chart, with what each book made in each stretch.

## Fine-tuning switch dates

In "My own dates", the Fine-tune button tries every trading day within a chosen number of days (10 by default)
either side of each switch date, one date at a time with the others kept still. It shows the best nearby day, how
much it adds, the "good range" (days within 1 point of the best: wide means the exact day hardly matters) and a
small chart of the result by day. "Move every date to its best day" applies them all. The fine-tune results are
included in the export. All of this is hindsight.

## Export and import

Export saves a JSON file with the base, candidates, filter, gap settings, your switch dates (and who takes
over at each), the switch table and the day-by-day switched curve. Import loads such a file back into the page.

## How a switch is counted

Every book (version or idea) runs every day from 2 Jan 2024 on real option prices. On a switched day the page uses
that book's % move for the day. Real life would also pay to sell one set of options and buy another, so switched
results are a little flattering. The ideas' prices end where our saved option prices end; after that the base is used.

## Adding a candidate

Save its day-by-day value of $100,000 from 2 Jan 2024 as a CSV (date, value), then:

    python -m research.switcher add --id c69 --kind idea --name "#69 pricey far calls" --short "#69" \
        --description "Plain-English description" --curve path/to/curve.csv

Only money curves go in `research/results/switcher.json`, never option prices.
