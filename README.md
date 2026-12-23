# Sovereign Rates PM Desk

*Model signals, discretionary calls, live P&L across euro-area, UK, US and Japanese government bonds.*

> **Not investment advice.** Model output and paper trades are for research and discussion only. Live dashboard: [vedantvijay-jpg.github.io/sovereign-rates-pm-desk](https://vedantvijay-jpg.github.io/sovereign-rates-pm-desk/) · Calls and readings on [Marketpad](https://marketpadvv.com).

A simulated portfolio-manager desk for sovereign rates. **14 indicators** (trend, value, carry, fair value, TARGET2 flows, policy pricing, bank stress and more) are turned into walk-forward expected values, risk-calibrated odds and **conviction tiers**, which are validated on a 2019–26 holdout. The PM then makes **discretionary calls**, recording the model's reason separately from their own. The calls run through a trade blotter with targets, stops and **live P&L**. The desk is built around:

* a **sovereign–bank doom-loop monitor**: spreads versus bank stress, with flags for when the two reinforce each other
* **shock transmission** to bank balance sheets (a VAR estimated on the 2008–13 euro crisis, with CET1 stress)
* **macro stress tests** and **lasso and factor-model fair values** for 17 spreads, yields and curves
* a **paper-trading layer**: signal backtests, and a public call log with attribution of model versus discretion.

**pandas** loads, aligns and resamples the data: `read_csv`, `reindex`, `resample`, `ffill` and time interpolation into monthly and daily DataFrames. **numpy** does the models and arithmetic: rolling statistics, the doom-loop score, the VAR and bootstrap, the regressions and the backtest. The hand-off is `data.Panel`, a thin DataFrame wrapper whose `P[col]` returns a float64 array. Charts use Plotly (interactive) and matplotlib (static).

```bash
pip install -r requirements.txt
python run.py                 # downloads data (cached 12h), builds everything
open output/dashboard.html
```

```bash
python run.py --scenario "CPI=3,POLICY=1.5,DEBT=5,GDP=-2,UNEMP=1"   # custom macro stress
python run.py --refresh       # force re-download
python run.py --no-feedback   # stress tests without doom-loop amplification
```

## PM decision sheet

**Instruments (17):** the IT, FR, ES, PT and GR spreads to Bunds, FR-IT, UK-DE and US-DE; UK, US and JP 10Y; the UST 2s10s, Bund 2s10s, Gilt 5s10s and JGB 2s10s curves; and the UST and JGB 10s30s curves.

**Directional indicators:** value, trend, carry, macro fair value, policy momentum, market-implied policy pricing (short yield − policy rate), bank stress, VIX and MOVE.
* Each indicator gets **one coefficient, estimated on all instruments together** and walk-forward, so no future data is used. This pooling gives about 15× the data of any single instrument.
* The composite sums the forecasts of the indicators whose past pooled IC is positive (indicators with zero or negative IC are left out).
* Pooled, **trend** (IC ≈ 0.10, t ≈ 4.4) and **value** (IC ≈ 0.06, t ≈ 2.3) are significant.

**Risk indicators:** doom loop and bond vol.
* They predict the *size* of the next 3-month move, not its direction. The walk-forward IC against realised move size is about 0.19, and up to 0.5–0.6 for the doom loop on euro spreads.
* They scale σ, which drives the odds, the bull/bear bands and the suggested size.
* The 'risk regime' multiplier shows today's σ relative to normal conditions.

For each instrument the sheet reports the expected 3-month move, P(level falls), EV P&L including carry, edge (EV/σ), a suggested DV01, per-instrument diagnostics, scenarios (bull/base/bear, historical analogues, stress tests), and **your call blended with the model**.

**Doom-loop channel data (ECB):** banks' holdings of their own government's debt as a share of their assets ("home bias", monthly since 1997) and TARGET2 balances (since 2008). Also included are the Economic Policy Uncertainty indices (policyuncertainty.com). TARGET2 outflow is a strong directional signal (IC +0.12 overall, +0.10 in the holdout). Home bias flipped sign after the 2012 ECB backstop, so it gets zero weight. For Italy and France, the sovereign share of bank assets in the CET1 stress now comes from the ECB data.

**Fair value (lasso and macro factor model):** `doomloop/fairvalue.py` estimates where each instrument *should* trade, using about 17 candidate drivers. These cover policy, inflation and its momentum, unemployment, growth, debt/GDP, deficit/GDP, bank stress, home bias, TARGET2, policy uncertainty, VIX/MOVE, and Bund/UST anchors. Euro spreads use the country-minus-Germany differential of each driver.
* **Lasso** (coordinate descent in numpy) keeps only the drivers that matter. Its penalty is chosen by rolling-origin cross-validation (four 12-month blocks).
* **Factor model:** PCA on the standardised drivers (80% of variance, at most 4 factors), then OLS on those factors.
* Both are fitted walk-forward on a rolling 10-year window and refitted quarterly.
* For each instrument the dashboard shows FV, the gap, its half-life, the in-sample 3-month convergence, the selected drivers with their contributions and 12-month FV attribution, and the factor loadings.
* **Out of sample, gaps have *not* reliably closed** (pooled IC of gap vs the next move: +0.04 at 3 months, about 0 at 12 months; negative would mean closing). Fair value is therefore context for your thesis, not a timing signal. As indicators, the gaps get composite weight only if they earn it.

**Holdout:** signals from 2019 onwards are reported separately, in both the indicator league and the conviction tiers. Trend, value and TARGET2 hold up out of sample. Since 23 Dec 2026 the composite **sums** the forecasts of every indicator with positive past IC (averaging kept forecasts at single-indicator size). On that build the holdout tiers read: High 53% hit, +0.07σ per trade (113 signals); Medium 62%, +0.21σ (198). A tier whose holdout average is not positive is flagged "not validated" on the dashboard. Every call also shows a separate direction score and carry score, and a 1-month view where the data is current. The dashboard and the Marketpad widget show the live figures from each build; treat a tier as a ranking of signal strength, not a promise of hit rate.

Data notes: US yields come from the official Treasury curve. Policy rates are BoE Bank Rate (UK), the 3M T-bill (US) and the OECD 3M rate (euro area, Japan). Carry on cross-currency spreads (UK-DE, US-DE) is each leg's yield minus its own short rate; on same-currency spreads it is the yield spread. Roll-down is not modelled. The UK's policy-pricing tenor is 5Y, because no free BoE 2Y series was found. Euro-area spreads before 1999 are excluded. The French 10Y is extended past the latest ECB month with daily TEC 10 averages (Banque de France Webstat; the ECB series equals the TEC 10 average). Open calls on euro spreads (FR-IT) are marked by hand between ECB monthly releases: France from Agence France Trésor's TEC 10, Italy from the Il Sole 24 Ore Radiocor close of the benchmark BTP, until Bloomberg data replaces them (late January 2027, after a week of overlap to measure the gap between the sources). Each mark's sources are in its commit message.

```bash
cp views.example.toml views.toml           # your standing views
python pm.py                               # scoreboard
python pm.py IT-DE --view -15 --weight 0.7 # drill-down with your call blended in
```

Each run logs model-vs-your-call snapshots to `ledger/pm_calls.jsonl`, so your calls can later be scored against the model. Exports: `output/pm_sheet.json` and `output/pm_sheet.csv`.

**Conviction tiers.** Today's edge (EV including carry, divided by σ) is ranked against every signal the model has produced. Each past signal was ranked walk-forward, against only what came before it.

| Tier | Percentile | Historical hit rate | Avg P&L per trade |
|---|---|---|---|
| High | ≥ 90 | ~59% | ~+0.14σ |
| Medium | 80–90 | ~61% | ~+0.08σ |
| Low | 60–80 | ~56% | ~+0.07σ |
| Noise | < 60 | ~52% | ~+0.04σ |

The figures are recomputed every run. Indicator agreement was tested as a second criterion and didn't help, so it's shown for context only. When your view is blended in, its tier shows how strong the blended call is, but the track record belongs to the model. `ledger/pm_calls.jsonl` builds your own.

**Read the signal quality column.** Labels are calibrated to macro norms: Strong means IC ≥ 0.10 and significant, Moderate ≥ 0.05, Weak ≥ 0.02. Even the best directional signals are modest (IC about 0.1), so treat the EVs as evidence for your call, not as the call. The t-stats treat instruments as independent, so correlated spreads overstate them somewhat.

## Daily workflow: from model to your calls

```bash
python run.py                      # refresh data, full dashboard (private: includes your views + book)
python pm.py                       # scoreboard, sorted by conviction
python pm.py IT-DE                 # drill-down before you decide
```

```bash
# record a call when you put it on (pass --level for your actual fill)
python trade.py open IT-DE tightener --dv01 5000 --target 105 --stop 135 --thesis "TARGET2 stable, carry"
python trade.py open UK-DE tightener --dv01 4000 --target auto --stop auto --expires 2027-03-31
python trade.py list               # MTM, risk, and whether the model still agrees
python trade.py close 1 --level 112.5
```

**Auto-exits:** `--target` and `--stop` are levels in bp, and `auto` sets them 1σ of 3-month risk in your favour or against you. `--expires` closes the trade on a date. Every run of `run.py`, `pm.py` or `trade.py` checks the price path since entry: daily where available, monthly for the euro periphery spreads. Trades whose target, stop or expiry was hit are closed on the day it happened, even if you run the model days later. Targets fill at the target level (a resting order). Stops fill at the level actually seen that day, since gaps can make them worse.

Each trade stores the model's call and conviction at entry. The dashboard's **My book** section, and `trade.py list`, then split your closed P&L into *agreed with model* and *overrode model*, so over time you can show where your judgement adds value. Your trades live in `ledger/trades.csv`, which you can edit in a spreadsheet. Standing views go in `views.toml`. Both are git-ignored, so they stay private.

These are paper trades. For real execution you'd place orders with your broker, for example via the BTP/OAT/Bund/Gilt/UST/JGB futures, and then record the fill here.

## Publishing (GitHub Pages + your website)

* `python run.py --web` writes `site/`: a lighter dashboard (Plotly loaded from CDN), `pm_sheet.json` with the machine-readable readings, and `summary.png`. It **leaves out your views and your book**.
* `.github/workflows/dashboard.yml` rebuilds and publishes `site/` to GitHub Pages every weekday at 06:17 UTC, and on demand from the Actions tab. One-time setup: repo **Settings → Pages → Source: GitHub Actions**.
* On your website, either link to or iframe `https://vedantvijay-jpg.github.io/sovereign-rates-pm-desk/`, or show live readings with the snippet in `docs/embed_example.html`, which fetches `pm_sheet.json`.
* To publish a live track record, remove `ledger/trades.csv` from `.gitignore`, commit your trades, and drop `--web`'s book exclusion in `run.py`.

## Project layout

| File | What it does |
|---|---|
| `doomloop/config.py` | Countries, data-series IDs, **bank balance-sheet assumptions**, palette |
| `doomloop/data.py` | Fetches the data, parses it into pandas Series, aligns and resamples it into monthly and daily DataFrames, saves `data/panel_*.pkl` |
| `doomloop/analytics.py` | Spreads, causal rolling stats, bank-stress index, doom-loop score |
| `doomloop/transmission.py` | VAR(1) and impulse responses, macro stress regression, CET1 transmission, scenarios |
| `doomloop/backtest.py` | Signal engine, P&L with carry and costs, metrics, parameter sweep, persistent `PaperBook` ledger |
| `doomloop/dashboard.py` | Plotly HTML dashboard and matplotlib summary PNG |
| `doomloop/indicators.py` | Instruments and the 10-indicator set |
| `doomloop/ev.py` | Walk-forward EV engine, IC, composite, scenarios, analogues, sizing |
| `doomloop/pm_sheet.py` | Views and blending, call log, text report, dashboard section |
| `pm.py` | PM decision sheet CLI |
| `trade.py`, `doomloop/book.py` | Trade blotter: open/close calls, mark to market, attribution vs the model |
| `.github/workflows/dashboard.yml` | Scheduled rebuild + GitHub Pages deploy |
| `run.py` | Orchestrates the run and generates the "trends today" commentary |

## Data sources (all free, no API keys)

| Data | Source |
|---|---|
| IT / FR / DE 10Y, monthly | ECB long-term convergence rates (`IRS`) |
| DE 10Y, daily | Bundesbank |
| UK 10Y, daily | Bank of England (`IUDMNZC`) |
| JP 10Y / 30Y, daily | Japan Ministry of Finance |
| US 10Y / 30Y, daily | CBOE `^TNX` / `^TYX` via Yahoo |
| Systemic stress | ECB CISS (IT, FR, GB, US) |
| Bank equities | Yahoo: ISP/UCG/BAMI, BNP/GLE/ACA, HSBA/BARC/LLOY/NWG, JPM/BAC/C/WFC, MUFG/SMFG/Mizuho |
| Inflation | ECB HICP + Eurostat (IT, FR), OECD CPI (UK, US, JP; JP extended with OECD Economic Outlook) |
| Unemployment, 3M rates | OECD |
| Debt/GDP, real GDP growth | OECD Economic Outlook (annual, incl. current-year projection) |

There is no free daily BTP/OAT feed, so euro-area spreads are monthly. UK-DE and US-DE run daily.

## Methodology

**Doom-loop score.** Euro members use the spread to Bunds as their sovereign stress metric (credit and redenomination risk). Own-currency sovereigns use the 10Y yield level, because there the channel is duration losses on bank bond books (US 2023, UK LDI 2022, JGB normalisation).

```
z_sov    = 10y rolling z-score of the sovereign metric
z_bank   = mean z of [bank equity drawdown, bank realised vol, ECB CISS]
rho      = 24m correlation of monthly changes
score    = sqrt(max(z_sov,0) * max(z_bank,0)) * max(0.5 + rho, 0)
```

Regimes: `<0.25` Calm, `<0.6` Watch, `<1.0` Alert, `>=1.0` Doom loop.

**Shock transmission.** A VAR(1) on Δ[sovereign metric, bank-stress index], with Cholesky impulse responses and 68% residual-bootstrap bands, is estimated on the crisis window and on the full sample. The *amplifier* is the long-run sovereign response with the bank-feedback cross terms switched on, divided by the response with them switched off. Bank capital transmission:

```
dCET1 = sov_share * duration * dy * fv_share / rwa_density
```

**Stress tests.** The 12-month change in the sovereign metric is regressed on 12-month changes in the macro drivers. Each country gets its own OLS, shrunk toward the pooled panel with ridge and sign-restricted, and standard errors are Newey-West. Macro scenarios are then scaled by the crisis amplifier (capped at 2×) and mapped to CET1. Historical scenarios replay each country's actual moves in 2010-11, during the 2022 LDI crisis and over the 2022-23 rates shock.

**Paper trading.** DV01-neutral 10Y spread trades. The strategy fades z-score extremes (with stops) and switches to a widener when the doom-loop conditions fire. Execution is next-bar, and carry and costs are included. `ledger/*.json` keeps a persistent book: each run appends any new trades and marks the open position to market.

## Caveats

* The `BANK_BOOK` parameters in `config.py` are **illustrative**, except the Italian and French sovereign share of bank assets, which comes from the ECB's monthly bank balance-sheet data. Calibrate them to the EBA transparency exercise, FR Y-9C and the BoJ FSR before you rely on CET1 figures.
* The 12-month regressions use overlapping observations and show association, not causation. The VAR is reduced-form.
* Debt/GDP is the OECD gross-financial-liabilities measure, which is higher than Maastricht debt for some countries. Current-year values are OECD projections.
* Coefficients with the wrong economic sign are pinned to priors (debt: 0.5–4 bp per pp of debt/GDP, from the literature). They are marked `*` in the dashboard.
* FRED is not used because it throttles scripted clients. `data.fred()` is still available if you have an API key or a different network.
* The monthly backtests contain few trades, so read the Sharpe ratios together with the parameter sweep heatmap.


## Data attribution

* ECB, Eurostat, OECD, Bank of England, US Treasury, Bundesbank and Japan Ministry of Finance data are used under their public-reuse terms, with attribution.
* Economic Policy Uncertainty: Baker, S.R., Bloom, N. and Davis, S.J. (2016), "Measuring Economic Policy Uncertainty", *Quarterly Journal of Economics* 131(4); data from policyuncertainty.com.
* Bank equity baskets, VIX and the ICE BofA MOVE index come via Yahoo Finance. They are published only as derived statistics (stress z-scores and deviations from their means), never as raw prices.

## Licence

MIT. See `LICENSE`.
