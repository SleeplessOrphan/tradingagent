# Glossary: the trading words our reports use

This page is for anyone new to trading, including Kirsten. Whenever a report uses a trading word, it means what is
written here. Words are in alphabetical order.

## Backtest

A pretend run of a trading version over past days, to see what it would have done. Nothing real is bought or sold.
It is like checking last year's weather forecast against what really happened.

## Calendar spread

Two options on the same stock bought and sold together, with the same strike but different expiry dates. The idea is
to profit from time passing and from the price staying near the strike. It costs a small amount to open.

## Call

An option that gains value when the stock price goes up. You buy a call if you think the stock will rise. Example: you
buy a call on a stock at $100, it climbs to $110, and the call is worth more.

## Champion and challenger

The champion is the version that trades right now on our paper account (the practice account that uses pretend
money). A challenger is a new version trying to take its place. A challenger only becomes champion if it passes the
tests a new version must pass to replace the old one, including winning from 3 of 5 start dates.

## CPI

The monthly report on how much everyday prices have risen, called the Consumer Price Index. Markets often jump around
on the day it comes out. We call these CPI days.

## Credit spread

Two options sold and bought together, so that you are paid some money up front. You keep that money if the stock
stays on the right side of a chosen price. Your loss is limited because the second option covers part of it.

## Disclosed politician trade

A stock purchase or sale that a member of Congress has reported publicly. They are allowed to report it days or weeks
after it happened. So we only use the trade from the day the report was published, not the day it happened.

## "Double the S&P"

The contest goal of earning twice what the S&P 500 earned over the same days. Example: if the S&P 500 gains 20%, doubling
it means gaining 40%.

## Expiry

The date an option stops existing. Before that date you can sell it, or use it. After that date it is worthless if it
did not work out. Example: an option with expiry on 20 March cannot be traded on 21 March.

## Fed day

A day when the US central bank (the Fed) announces whether it will change interest rates. Markets often move sharply on
these days. We mark them because a version may behave differently on them.

## Insider purchase (Form 4)

When a boss or director of a company buys shares in their own company. They must file a short public form, called Form 4,
within a few days. We treat it as a hint, and only use it from the day the form was published.

## Jobs report

A monthly report on how many people have jobs, usually published on the first Friday of the month. It often moves the market.
We treat the day it comes out as a special day.

## Look-ahead (peeking)

Accidentally using information from the future that nobody could have known at the time. Example: trading on Monday
using a report that only came out on Tuesday. It makes results look better than real life, so we guard against it.

## Option

A contract that gives you the right, but not the duty, to buy or sell a stock at a set price before a set date. You pay
a small price for it, and the most you can lose when you buy one is that price. Calls and puts are the two kinds.

## Overlay

An extra rule laid on top of a trading version to change what it does in some situations. Example: trade smaller on
days when the market is likely to jump. We test whether each overlay helps before using it.

## Publication date

The day a piece of information became public. We only act on information from its publication date onwards, because
before that day nobody outside could have known it. This is how we avoid peeking.

## Put

An option that gains value when the stock price goes down. You buy a put if you think the stock will fall. Example: you
buy a put on a stock at $100, it drops to $90, and the put is worth more.

## Real-priced vs estimated trade

A real-priced trade uses an option price that was actually quoted in the market on that day. An estimated trade uses a
price worked out by a formula because no real price was found. A result only counts as "real" when at least 90% of its
trades are real-priced.

## Return

How much money was made or lost, shown as a percentage of the money you started with. Example: starting with $1,000 and
ending with $1,100 is a return of +10%.

## S&P 500 and SPY

The S&P 500 is a list of 500 large US companies, and its ups and downs are used as the "market". SPY is a fund (a single
thing you can buy that holds a little of all those companies) that follows it. Our reports compare against buying SPY and holding it over the same days.

## Signal

A clue that a version uses to decide whether to trade. Example: a forecast that a stock will rise, or a report that
just came out. A signal is a hint, not a promise.

## Smooth, flat and jumpy markets

Three kinds of three-month stretch in the market, judged by the S&P 500. Jumpy means big daily swings, or a fall of
about 8% or more from a recent high. Flat means not jumpy and ending close to where it started. Smooth means not jumpy
but a steady move, either a steady climb or a steady slide. We check each version in all three, because one that only
works in one is risky.

## Start date

The day a backtest begins. A version can look good from one start date by luck, so we test from 5 different ones. A
new version must win from at least 3 of those 5 to count.

## Strike

The set price in an option contract. Example: a call with a strike of $100 lets you buy the stock for $100, whatever its
price is on the day.

## Volatility and VIX

Volatility is how much and how fast prices swing. The VIX is a well-known number that shows how big a swing the market
expects soon. A high VIX means nervous markets and a low one means calm markets.

## Walk-forward

A fair way to test: move through time one step at a time, and at each step only use what was known up to then. Like
taking an exam where you only see the questions as they are asked. It stops peeking.

## Worst dip (drawdown)

The biggest drop from a high point down to a later low point, before things recover. Example: an account that grows to
$1,200 and then falls to $1,000 had a worst dip of about 17%.
