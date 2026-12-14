"""Static configuration: countries, data series, bank-balance-sheet assumptions, palette.

Everything that is an *assumption* rather than downloaded data lives here so it can
be reviewed and recalibrated in one place.
"""

COUNTRIES = ["IT", "FR", "UK", "US", "JP"]
BENCHMARK = "DE"  # 10Y Bund = euro-area risk-free anchor

NAMES = {"IT": "Italy", "FR": "France", "UK": "United Kingdom", "US": "United States",
         "JP": "Japan", "DE": "Germany"}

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
            "ITA+FRA+GBR+JPN+USA.M.N.CPI.PA._T.N.GY?startPeriod=1990-01&format=csv")

# Monthly 10Y benchmark yields (long history, covers 2008-12 crisis)
MONTHLY_YIELDS = {
    "IT": ("ecb", "IRS/M.IT.L.L40.CI.0000.EUR.N.Z"),
    "FR": ("ecb", "IRS/M.FR.L.L40.CI.0000.EUR.N.Z"),
    "DE": ("ecb", "IRS/M.DE.L.L40.CI.0000.EUR.N.Z"),
    # UK / US / JP monthly = monthly mean of the daily series below
}
# Daily 10Y yields (where free daily data exists; no free daily BTP/OAT feed)
DAILY_YIELDS = {
    "US": ("yahoo", "^TNX"),   # CBOE 10Y Treasury yield index (%)
    "UK": ("boe", "IUDMNZC"),
    "JP": ("mof", "10Y"),
    "DE": ("buba", "D.I.ZST.ZI.EUR.S1311.B.A604.R10XX.R.A.A._Z._Z.A"),
}
EXTRA_DAILY = {"US30Y": ("yahoo", "^TYX"), "JP30Y": ("mof", "30Y")}

# ECB Composite Indicator of Systemic Stress (daily, 0-1). No Japan series.
CISS = {c: f"CISS/D.{k}.Z0Z.4F.EC.SS_CIN.IDX"
        for c, k in {"IT": "IT", "FR": "FR", "UK": "GB", "US": "US"}.items()}

# Global risk gauges (Yahoo): equity implied vol and ICE BofA MOVE (Treasury implied vol)
GLOBAL_RISK = {"VIX": "^VIX", "MOVE": "^MOVE"}

# Listed bank baskets (equal-weighted) used for the bank-stress index
BANKS = {
    "IT": ["ISP.MI", "UCG.MI", "BAMI.MI"],
    "FR": ["BNP.PA", "GLE.PA", "ACA.PA"],
    "UK": ["HSBA.L", "BARC.L", "LLOY.L", "NWG.L"],
    "US": ["JPM", "BAC", "C", "WFC"],
    "JP": ["8306.T", "8316.T", "8411.T"],
}

# Macro drivers. FRED throttles scripted clients hard, so macro comes from OECD SDMX,
# including the OECD Economic Outlook (annual, with projections for the current year).
OECD = "https://sdmx.oecd.org/public/rest/data/{}?startPeriod=1990-01&format=csv"
OECD_UNEMP = "OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M,1.0/ITA+FRA+GBR+JPN+USA..._Z.Y._T.Y_GE15..M"
OECD_SHORT = "OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0/ITA+FRA+GBR+JPN+USA.M.IR3TIB.PA....."
OECD_EO = "OECD.ECO.MAD,DSD_EO@DF_EO,/ITA+FRA+GBR+JPN+USA.{}.A"
EO_DEBT, EO_GDP, EO_CPI = "GGFLQ", "GDPV_ANNPCT", "CPI_YTYPCT"
#  GGFLQ: general-government gross financial liabilities, % GDP (OECD definition,
#  higher than Maastricht debt for some countries); GDPV_ANNPCT: real GDP growth.
# Monthly CPI (y/y): ECB HICP for euro members, OECD for UK/US; Japan's OECD monthly
# series stops in 2021 and is extended with the Economic Outlook annual figure.
ECB_HICP = {"IT": "ICP/M.IT.N.000000.4.ANR", "FR": "ICP/M.FR.N.000000.4.ANR"}
# ECB's annual-rate HICP series ends Dec-2025 (ECOICOP v2 switch): splice Eurostat
EUROSTAT_HICP = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/prc_hicp_minr"
                 "?geo={}&unit=RCH_A&coicop18=TOTAL&format=JSON")
OECD_CODES = {"ITA": "IT", "FRA": "FR", "GBR": "UK", "JPN": "JP", "USA": "US"}

# Sovereign stress metric used in the doom-loop monitor. Euro members cannot print
# their own currency, so the redenomination/credit channel shows up in the spread to
# Bunds. For own-currency sovereigns the bank channel is duration loss on the yield
# level itself (cf. US regional banks 2023, UK LDI 2022, JGB normalisation).
SOV_METRIC = {"IT": "IT-DE", "FR": "FR-DE", "UK": "UK 10Y", "US": "US 10Y", "JP": "JP 10Y"}

SPREADS = {  # name: (long-yield leg, minus leg)
    "IT-DE": ("IT", "DE"), "FR-DE": ("FR", "DE"), "FR-IT": ("FR", "IT"),
    "UK-DE": ("UK", "DE"), "US-DE": ("US", "DE"), "UK-US": ("UK", "US"),
    "JP-US": ("JP", "US"),
}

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
