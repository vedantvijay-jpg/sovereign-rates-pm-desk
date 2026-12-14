# Sovereign–Bank Doom-Loop Monitor

A dashboard that tracks 10Y sovereign spreads against bank-stress indicators for **Italy, France, the UK, the US and Japan** (benchmarked to the German Bund) and flags sovereign–bank doom loops. It also:

* models how a shock moves through to bank balance sheets, using VAR dynamics estimated on the 2008-13 Eurozone crisis
* stress-tests spreads against changes in vital economic data (policy rate, inflation, unemployment, debt/GDP, growth)
* runs a paper-trading layer that backtests and books spread-widening and spread-tightening signals.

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

For each of 10 instruments (IT-DE, FR-DE, FR-IT, UK-DE and US-DE spreads; UK, US and JP 10Y outright; UST and JGB 10s30s), the model reads 10 indicators: doom loop, bank stress, bond-vol regime, value, trend, carry, macro fair value, policy momentum, VIX and MOVE. It turns each reading into an **expected 3-month move** using a walk-forward, drift-free regression, then reports:

* out-of-sample IC, its t-stat and hit rate (does this indicator actually work for this instrument?)
* how the instrument moved historically when the indicator was in today's quintile
* an IC-weighted composite EV, P(level falls), EV P&L incl. carry, edge (EV/σ) and a suggested DV01
* bull/base/bear, historical-analogue and stress scenarios with P&L
* **your call blended with the model** (from `views.toml`, the CLI, or live in the dashboard)

```bash
cp views.example.toml views.toml           # your standing views
python pm.py                               # scoreboard
python pm.py IT-DE --view -15 --weight 0.7 # drill-down with your call blended in
```

Each run logs model-vs-your-call snapshots to `ledger/pm_calls.jsonl`, so your calls can later be scored against the model. Exports: `output/pm_sheet.json` and `output/pm_sheet.csv`.

**Read the signal quality column.** Most single indicators have an out-of-sample IC near zero for 3-month yield moves, so treat the EVs as evidence for your call, not as the call.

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

* The `BANK_BOOK` parameters in `config.py` are **illustrative**. Calibrate them to the EBA transparency exercise, FR Y-9C and the BoJ FSR before you rely on CET1 figures.
* The 12-month regressions use overlapping observations and show association, not causation. The VAR is reduced-form.
* Debt/GDP is the OECD gross-financial-liabilities measure, which is higher than Maastricht debt for some countries. Current-year values are OECD projections.
* Coefficients with the wrong economic sign are pinned to priors (debt: 0.5–4 bp per pp of debt/GDP, from the literature). They are marked `*` in the dashboard.
* FRED is not used because it throttles scripted clients. `data.fred()` is still available if you have an API key or a different network.
* The monthly backtests contain few trades, so read the Sharpe ratios together with the parameter sweep heatmap.
