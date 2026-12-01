# World markets before the US opens

Run 2026-12-01 02:01 UTC. Jan 2024 onwards. Index prices from Yahoo Finance. Research only: nothing here changes trading.

## Verdict

- Asia's overnight move and the US opening gap: correlation 0.351 (t 10.1). This part is real but already in the price by 9:30, so we can't earn it.
- Asia's move and the US day AFTER the open: correlation -0.099 (t -2.67, same direction on 51% of days); next 5 days: -0.041 (t -1.1).
- Asia's surprise (its move minus what the previous US day predicted) and the US day after the open: correlation -0.074 (t -2.0).
- A t of 2 or more (either sign) is the usual bar for 'probably not luck'. Signals over the bar for the US day after the open: asia, asia_surprise, ^N225, europe_gap.
- v14 trades opened after a big Asia fall: 17 trades, 17 calls, result $+31,931, average option return +72.3%.
- Option costs today (bid/ask gap on near-money calls): AAPL/MSFT worst 15.9%; world funds that pass the rule: EWG.

## Signals against US outcomes (correlation, t)

| Signal | SPY gap (priced in) | SPY open to close | SPY 5 days | QQQ open to close | QQQ 5 days |
|---|---|---|---|---|---|
| us_gap_itself | – | -0.091 (-2.5) | +0.005 (+0.1) | – | – |
| asia | +0.351 (+10.1) | -0.099 (-2.7) | -0.041 (-1.1) | -0.093 (-2.5) | -0.043 (-1.2) |
| asia_surprise | +0.428 (+12.8) | -0.074 (-2.0) | -0.001 (-0.0) | -0.072 (-1.9) | -0.007 (-0.2) |
| ^N225 | +0.363 (+10.2) | -0.115 (-3.0) | -0.042 (-1.1) | -0.106 (-2.8) | -0.050 (-1.3) |
| ^HSI | +0.222 (+6.0) | -0.059 (-1.6) | -0.026 (-0.7) | -0.060 (-1.6) | -0.019 (-0.5) |
| europe_gap | +0.395 (+11.5) | -0.186 (-5.1) | -0.132 (-3.6) | -0.162 (-4.4) | -0.129 (-3.5) |
| europe_day | +0.513 (+16.1) | +0.043 (+1.2) | -0.013 (-0.4) | +0.032 (+0.9) | -0.035 (-0.9) |

## Robustness (SPY open to close)

| Signal | Beyond the US gap itself | Without April 2025 | Half-years |
|---|---|---|---|
| us_gap_itself | – | – | 2024 H1 -0.07, 2024 H2 -0.02, 2025 H1 -0.14, 2025 H2 -0.17, 2026 H1 -0.04, 2026 H2 -0.02 |
| asia | -0.071 (-1.9) | -0.022 (-0.6) | 2024 H1 +0.01, 2024 H2 +0.03, 2025 H1 -0.28, 2025 H2 -0.09, 2026 H1 -0.08, 2026 H2 +0.10 |
| asia_surprise | -0.039 (-1.1) | -0.030 (-0.8) | 2024 H1 -0.00, 2024 H2 +0.04, 2025 H1 -0.19, 2025 H2 -0.09, 2026 H1 -0.12, 2026 H2 +0.04 |
| ^N225 | -0.088 (-2.3) | -0.021 (-0.5) | 2024 H1 -0.03, 2024 H2 +0.03, 2025 H1 -0.40, 2025 H2 -0.14, 2026 H1 -0.12, 2026 H2 +0.18 |
| ^HSI | -0.034 (-0.9) | -0.013 (-0.3) | 2024 H1 +0.07, 2024 H2 +0.02, 2025 H1 -0.16, 2025 H2 -0.02, 2026 H1 -0.01, 2026 H2 -0.09 |
| europe_gap | -0.162 (-4.4) | -0.042 (-1.1) | 2024 H1 +0.04, 2024 H2 +0.06, 2025 H1 -0.34, 2025 H2 -0.15, 2026 H1 -0.13, 2026 H2 +0.09 |
| europe_day | +0.107 (+2.9) | +0.194 (+5.3) | 2024 H1 +0.08, 2024 H2 +0.18, 2025 H1 -0.22, 2025 H2 +0.28, 2026 H1 +0.20, 2026 H2 +0.29 |

## US day after the open, by Asia's overnight move

| Asia | Days | SPY avg | SPY up share | SPY next 5 days avg |
|---|---|---|---|---|
| big fall (1.5%+) | 51 | +0.37% | 59% | +0.78% |
| fall | 208 | -0.10% | 47% | +0.00% |
| flat | 169 | +0.07% | 57% | +0.36% |
| rise | 221 | +0.02% | 54% | +0.41% |
| big rise (1.5%+) | 80 | -0.12% | 48% | +0.14% |

Half-years (Asia vs SPY open to close): 2024 H1 +0.01, 2024 H2 +0.03, 2025 H1 -0.28, 2025 H2 -0.09, 2026 H1 -0.08, 2026 H2 +0.10

## v14's real-price trades by Asia's move on the entry day

| Entry day | Trades | Calls | Puts | Result | Avg option return | Wins |
|---|---|---|---|---|---|---|
| after a big Asia fall | 17 | 17 | 0 | $+31,931 | +72.3% | 59% |
| after an Asia fall | 29 | 29 | 0 | $+19,221 | +21.9% | 41% |
| after a flat Asia | 24 | 24 | 0 | $+28,473 | +54.0% | 50% |
| after an Asia rise | 24 | 24 | 0 | $-5,556 | -5.1% | 33% |
| after a big Asia rise | 9 | 9 | 0 | $+7,952 | +41.8% | 56% |

Skip v14's calls after a big Asia fall (rough): 17 trades skipped, which made $+31,931 between them.

## Options on world funds against Kirsten's cost rule

Quotes as of the run time. Outside US market hours (9:30 am to 4 pm New York) quotes are stale and gaps look wider, so compare funds with the AAPL/MSFT rows from the same run.

| Fund | Market | Expiry | Strikes | Median bid/ask gap | Open interest | Volume |
|---|---|---|---|---|---|---|
| EWJ | Japan | 2026-12-24 | 5 | 193.8% | 1 | 1 |
| FXI | China / Hong Kong | 2026-12-24 | 4 | 149.1% | 31 | 11 |
| EWU | UK | 2027-01-15 | 2 | 190.9% | 39 | 2 |
| VGK | Europe | 2027-01-15 | 4 | 170.7% | 9 | 0 |
| EWG | Germany | 2027-01-15 | 4 | 15.3% | 453 | 31 |
| AAPL | yardstick | 2026-12-24 | 7 | 15.9% | 590 | 379 |
| MSFT | yardstick | 2026-12-24 | 10 | 10.5% | 79 | 20 |
| SPY | yardstick | 2026-12-24 | 66 | 10.1% | 266 | 47 |
| QQQ | yardstick | 2026-12-24 | 62 | 2.2% | 159 | 27 |
