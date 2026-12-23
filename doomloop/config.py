"""Static configuration: countries, data series, bank-balance-sheet assumptions, palette.

Everything that is an *assumption* rather than downloaded data lives here so it can
be reviewed and recalibrated in one place.
"""

COUNTRIES = ["IT", "FR", "UK", "US", "JP"]          # core: full dashboard + stress tests
PERIPHERY = ["ES", "PT", "GR"]                      # extra euro periphery: doom loop + PM sheet
DOOM_COUNTRIES = COUNTRIES + PERIPHERY
BENCHMARK = "DE"  # 10Y Bund = euro-area risk-free anchor

NAMES = {"IT": "Italy", "FR": "France", "UK": "United Kingdom", "US": "United States",
         "JP": "Japan", "DE": "Germany", "ES": "Spain", "PT": "Portugal", "GR": "Greece"}

# Fixed categorical order (colour follows the entity, never its rank).
COLORS = {"IT": "#257de0", "FR": "#f47230", "UK": "#00b894", "US": "#f2a600",
          "JP": "#ee7fac", "DE": "#7a7a7a"}
STATUS = {"Calm": "#0aac23", "Watch": "#fbb315", "Alert": "#f18a59", "Doom loop": "#dc3c3d"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# ---------------------------------------------------------------- data sources
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}&cosd=1985-01-01"
ECB = "https://data-api.ecb.europa.eu/service/data/{}?format=csvdata"
BOE = ("https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes"
       "&Datefrom=01/Jan/1990&Dateto=now&SeriesCodes={}&CSVF=TN&UsingCodes=Y")
BUBA = "https://api.statistiken.bundesbank.de/rest/data/BBSIS/{}?format=csv"
MOF_HIST = "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/historical/jgbcme_all.csv"
MOF_CUR = "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/jgbcme.csv"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{}?period1=631152000&period2=4102444800&interval=1d"
OECD_CPI = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/"
            "ITA+FRA+GBR+JPN+USA+ESP+PRT+GRC+DEU.M.N.CPI.PA._T.N.GY?startPeriod=1990-01&format=csv")

# Monthly 10Y benchmark yields (long history, covers 2008-12 crisis)
MONTHLY_YIELDS = {
    "IT": ("ecb", "IRS/M.IT.L.L40.CI.0000.EUR.N.Z"),
    "FR": ("ecb", "IRS/M.FR.L.L40.CI.0000.EUR.N.Z"),
    "DE": ("ecb", "IRS/M.DE.L.L40.CI.0000.EUR.N.Z"),
    "ES": ("ecb", "IRS/M.ES.L.L40.CI.0000.EUR.N.Z"),
    "PT": ("ecb", "IRS/M.PT.L.L40.CI.0000.EUR.N.Z"),
    "GR": ("ecb", "IRS/M.GR.L.L40.CI.0000.EUR.N.Z"),
    # UK / US / JP monthly = monthly mean of the daily series below
}
# Daily 10Y yields (where free daily data exists; no free daily BTP/OAT feed)
DAILY_YIELDS = {
    "US": ("ust", "10 Yr"),     # official US Treasury par yield curve
    "UK": ("boe", "IUDMNZC"),
    "JP": ("mof", "10Y"),
    "DE": ("buba", "D.I.ZST.ZI.EUR.S1311.B.A604.R10XX.R.A.A._Z._Z.A"),
}
# Extra tenors: curves + market-implied policy path (2Y vs policy rate). No free BoE
# 2Y series was found, so the UK uses 5Y (BoE nominal zero-coupon) for its short leg.
EXTRA_DAILY = {"US 30Y": ("ust", "30 Yr"), "US 2Y": ("ust", "2 Yr"), "JP 30Y": ("mof", "30Y"),
               "JP 2Y": ("mof", "2Y"), "DE 2Y": ("buba", "D.I.ZST.ZI.EUR.S1311.B.A604.R02XX.R.A.A._Z._Z.A"),
               "UK 5Y": ("boe", "IUDSNZC")}
UST_CURVE = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
             "daily-treasury-rates.csv/all/all?type=daily_treasury_yield_curve&field_tdr_date_value=all&page&_format=csv")

# ECB Composite Indicator of Systemic Stress (daily, 0-1). No Japan series.
CISS = {c: f"CISS/D.{k}.Z0Z.4F.EC.SS_CIN.IDX"
        for c, k in {"IT": "IT", "FR": "FR", "UK": "GB", "US": "US", "PT": "PT"}.items()}

# Global risk gauges (Yahoo): equity implied vol and ICE BofA MOVE (Treasury implied vol)
GLOBAL_RISK = {"VIX": "^VIX", "MOVE": "^MOVE"}

# Listed bank baskets (equal-weighted) used for the bank-stress index
BANKS = {
    "IT": ["ISP.MI", "UCG.MI", "BAMI.MI"],
    "FR": ["BNP.PA", "GLE.PA", "ACA.PA"],
    "UK": ["HSBA.L", "BARC.L", "LLOY.L", "NWG.L"],
    "US": ["JPM", "BAC", "C", "WFC"],
    "JP": ["8306.T", "8316.T", "8411.T"],
    "ES": ["SAN.MC", "BBVA.MC", "CABK.MC"],
    "PT": ["BCP.LS"],
    "GR": ["ETE.AT", "EUROB.AT", "TPEIR.AT"],
}

# Macro drivers. FRED throttles scripted clients hard, so macro comes from OECD SDMX,
# including the OECD Economic Outlook (annual, with projections for the current year).
OECD = "https://sdmx.oecd.org/public/rest/data/{}?startPeriod=1990-01&format=csv"
OECD_UNEMP = "OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M,1.0/ITA+FRA+GBR+JPN+USA+ESP+PRT+GRC+DEU..._Z.Y._T.Y_GE15..M"
OECD_SHORT = "OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0/ITA+FRA+GBR+JPN+USA+ESP+PRT+GRC+DEU.M.IR3TIB.PA....."
OECD_EO = "OECD.ECO.MAD,DSD_EO@DF_EO,/ITA+FRA+GBR+JPN+USA+ESP+PRT+GRC+DEU.{}.A"
EO_DEBT, EO_GDP, EO_CPI = "GGFLQ", "GDPV_ANNPCT", "CPI_YTYPCT"
EO_NETLEND = "NLGQ"   # general-government net lending, % GDP (deficit = minus this)
#  GGFLQ: general-government gross financial liabilities, % GDP (OECD definition,
#  higher than Maastricht debt for some countries); GDPV_ANNPCT: real GDP growth.
# Monthly CPI (y/y): ECB HICP for euro members, OECD for UK/US; Japan's OECD monthly
# series stops in 2021 and is extended with the Economic Outlook annual figure.
ECB_HICP = {c: f"ICP/M.{c}.N.000000.4.ANR" for c in ("IT", "FR", "ES", "PT", "GR", "DE")}
MACRO_COUNTRIES = DOOM_COUNTRIES + ["DE"]
# ECB's annual-rate HICP series ends Dec-2025 (ECOICOP v2 switch): splice Eurostat
EUROSTAT_HICP = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/prc_hicp_minr"
                 "?geo={}&unit=RCH_A&coicop18=TOTAL&format=JSON")
OECD_CODES = {"ITA": "IT", "FRA": "FR", "GBR": "UK", "JPN": "JP", "USA": "US",
              "ESP": "ES", "PRT": "PT", "GRC": "GR", "DEU": "DE"}

# Sovereign stress metric used in the doom-loop monitor. Euro members cannot print
# their own currency, so the redenomination/credit channel shows up in the spread to
# Bunds. For own-currency sovereigns the bank channel is duration loss on the yield
# level itself (cf. US regional banks 2023, UK LDI 2022, JGB normalisation).
SOV_METRIC = {"IT": "IT-DE", "FR": "FR-DE", "UK": "UK 10Y", "US": "US 10Y", "JP": "JP 10Y",
              "ES": "ES-DE", "PT": "PT-DE", "GR": "GR-DE"}

SPREADS = {  # name: (long-yield leg, minus leg)
    "IT-DE": ("IT", "DE"), "FR-DE": ("FR", "DE"), "FR-IT": ("FR", "IT"),
    "UK-DE": ("UK", "DE"), "US-DE": ("US", "DE"), "UK-US": ("UK", "US"),
    "JP-US": ("JP", "US"),
    "ES-DE": ("ES", "DE"), "PT-DE": ("PT", "DE"), "GR-DE": ("GR", "DE"),
}
# Official, current policy-rate series where the OECD 3M interbank proxy lags badly
POLICY_OVERRIDE = {"UK": ("boe", "IUDBEDR"),   # BoE Bank Rate
                   "US": ("ust", "3 Mo")}      # 3M T-bill (tracks fed funds)
# Short tenor used for market-implied policy pricing (short yield minus policy rate)
POLICY_PRICING_TENOR = {"US": "US 2Y", "JP": "JP 2Y", "UK": "UK 5Y", "EUR": "DE 2Y"}
EURO = {"IT", "FR", "DE", "ES", "PT", "GR"}

# ------------------------------------------------- bank balance-sheet assumptions
# ILLUSTRATIVE calibration of the domestic banking system's sovereign exposure.
# Sources to refine against: EBA transparency exercise (EU), BoE FSR (UK),
# FR Y-9C / FDIC QBP (US), BoJ Financial System Report (JP).
#   sov_share   domestic government bonds / total assets
#   duration    modified duration of that book (years)
#   fv_share    fraction marked to market through capital (FVOCI/AFS + trading)
#   rwa_density RWA / total assets
#   cet1        current CET1 ratio (%)
BANK_BOOK = {
    "IT": dict(sov_share=0.095, duration=5.0, fv_share=0.40, rwa_density=0.36, cet1=15.5),
    "FR": dict(sov_share=0.045, duration=6.0, fv_share=0.30, rwa_density=0.30, cet1=13.5),
    "UK": dict(sov_share=0.060, duration=6.0, fv_share=0.50, rwa_density=0.30, cet1=14.5),
    "US": dict(sov_share=0.100, duration=6.0, fv_share=0.40, rwa_density=0.55, cet1=13.0),
    "JP": dict(sov_share=0.090, duration=4.0, fv_share=0.60, rwa_density=0.40, cet1=12.5),
}
CET1_FLOOR = 10.5  # roughly Pillar 1 + Pillar 2R + buffers: breach => deleveraging

# Crisis window used to estimate "doom-loop regime" dynamics
CRISIS = ("2008-09", "2013-06")
EZ_CRISIS_EPISODE = ("2010-03", "2011-11")   # IT-DE: ~100bp -> ~500bp


# ---------------------------------------------------------------- doom-loop channel data (ECB)
# Domestic government debt securities held by domestic MFIs excl. NCB ("home bias"), and
# total MFI assets: ECB BSI, EUR mn, monthly from 1997. TARGET2 balances: ECB TGB, from 2008.
HOME_BIAS_COUNTRIES = ["IT", "FR", "ES", "PT", "GR", "DE"]
ECB_SOV_HOLDINGS = {c: f"BSI/M.{c}.N.A.A30.A.1.U6.2100.Z01.E" for c in HOME_BIAS_COUNTRIES}
ECB_BANK_ASSETS = {c: f"BSI/M.{c}.N.A.T00.A.1.Z5.0000.Z01.E" for c in HOME_BIAS_COUNTRIES}
ECB_TARGET2 = {c: f"TGB/M.{c}.N.A094T.U2.EUR.E" for c in HOME_BIAS_COUNTRIES}

# Economic Policy Uncertainty (Baker, Bloom & Davis; policyuncertainty.com), news-based, monthly
EPU_URL = "https://www.policyuncertainty.com/media/{}_Policy_Uncertainty_Data.xlsx"
EPU = {"IT": ("Europe", "Italy_News_Index"), "FR": ("Europe", "France_News_Index"),
       "ES": ("Europe", "Spain_News_Index"), "DE": ("Europe", "Germany_News_Index"),
       "UK": ("Europe", "UK_News_Index"), "US": ("US", "News_Based_Policy_Uncert_Index"),
       "JP": ("Japan", "News-based Economic Policy Uncertainty Index")}

# ---------------------------------------------------------------- pipeline settings
# Fetching, caching, alignment and validation knobs that used to be hard-coded in data.py.
# Changing any of the ALIGNMENT values below changes model output: review before editing.
PANEL_START = "1990-01-01"
HTTP_TIMEOUT = (10, 90)            # seconds: (connect, read) for requests
CURL_TIMEOUT = 120                 # seconds, curl fallback
FETCH_RETRIES = 3                  # attempts per URL, exponential back-off 1s, 2s, 4s
CACHE_HOURS = 12                   # raw downloads and built panels are reused for this long
MAX_STALE_CACHE_DAYS = 7           # a failed download may fall back to a cached copy at most this old
USER_AGENT = "Mozilla/5.0 (research script)"
FETCH_WORKERS = 8                  # parallel downloads

# forward-fill limits (in steps of the target grid: business days or months)
FFILL = {
    "daily_yield": 0,      # never: spreads only on days both markets have a real close
    "ciss": 3, "global_risk": 3, "bank_px": 5,           # business days
    "unemp": 3, "cpi": 3, "policy_oecd": 3, "policy_override": 2,
    "ecb_monthly": 2, "epu": 2,                          # months
}
SPLICE_MONTHS = 12         # overlap used to measure the ECB vs Bundesbank level gap
SPLICE_MIN_OVERLAP = 6

# freshness of the built panels: warn when the newest real daily close is older than this
MAX_DAILY_AGE_BDAYS = 4

# ---------------------------------------------------------------- data-cleaning and timing rules
# (approved in the Stage 3 review; each changes model output if edited)
# bank bad-print filter (data.filter_bad_prints)
SPIKE_RET = 0.40        # a daily move this large is a candidate bad print ...
SPIKE_REVERT_DAYS = 5   # ... if the price returns to within ...
SPIKE_REVERT_TOL = 0.05 # ... 5% of its pre-spike level within 5 trading days
MAX_DAILY_GAIN = 3.0    # +300% in a day is never genuine for these banks
# publication lag in months (reference month m first usable in the row for month m + lag,
# where a monthly row means "as of the end of that month"). Market data (yields, CISS, VIX,
# MOVE, banks, 3M rates, Bank Rate, T-bill) is known at month end: lag 0.
RELEASE_LAG = {
    "UNEMP": {"default": 1, "UK": 2, "GR": 2},   # UK LFS ~6 weeks after the 3-month period; ELSTAT ~2 months
    "CPI": {"default": 1},                       # national CPI/HICP final mid next month
    "ECB_BSI": {"default": 2},                   # bank holdings/assets: ~28 working days -> month m+2
    "TARGET2": {"default": 2},
    "EPU": {"default": 1},                       # published early in the following month
}

# ---------------------------------------------------------------- daily France 10Y between ECB releases
# The ECB's monthly French 10Y yield equals the monthly average of the daily TEC 10 (checked Sep-Nov
# 2026: 4.44 / 4.89 / 4.81 on both). Months after the latest ECB value are filled with TEC 10 monthly
# averages (same common partial-month window as the daily yields), basis-adjusted like the Bund splice.
# Access needs a Banque de France Webstat API key: in the cloud environment the network proxy adds it;
# in GitHub Actions it comes from the repository secret WEBSTAT_API_KEY. Without it the tail is skipped.
TEC10_EXPORT = ("https://webstat.banque-france.fr/api/explore/v2.1/catalog/datasets/observations/exports/json/"
                "?refine=series_key%3A%22FM.D.FR.EUR.FR2.BB.FRMOYTEC10.HSTA%22"
                "&where=time_period_end%20%3E%3D%20date%27{start}%27%20AND%20obs_value%20IS%20NOT%20NULL"
                "&select=obs_value%2Ctime_period_end")
TEC10_ENV_KEY = "WEBSTAT_API_KEY"

# ---------------------------------------------------------------- display: overlapping indicators
# These five all react to the same underlying move in the level (forecast correlations 0.5-0.64),
# so when most of a call's direction comes from them, summing counts similar evidence several
# times and the call reads more confident than it is. Display flag only: no effect on signals or size.
OVERLAP_GROUP = ["value", "trend", "macro_fv", "fv_lasso", "fv_factor"]
OVERLAP_FLAG_SHARE = 0.6

# conviction tiers rank today's edge against the signals of the last TIER_WINDOW_MONTHS only
# (walk-forward), not all history since 1996: the crisis years would otherwise set the yardstick.
TIER_WINDOW_MONTHS = 120
