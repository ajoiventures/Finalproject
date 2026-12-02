# %% [markdown]
# # Orlando Main Street Vacancy · URP6295
#
# A Main Street manager hears that a tenant is leaving and wants to know where to look first. This notebook answers three questions for Orlando's 12 Main Street districts, using only the City's public APIs.
#
# | Question | Output | One row is |
# |---|---|---|
# | Which storefronts should I check? | **Vacancy Screen**: buildings to check | A commercial building where every storefront business has closed |
# | Which businesses could report a closure next month? | **Closure Risk**: chance of a closure in December | An open storefront business |
# | What kind of business is likely to open next? | **Opening Mix**: chance of each business type | A district and business type |
#
# Every source is downloaded live and limited to records dated on or before the **November 30, 2026** cutoff. Choose **Runtime → Run all**; a fresh run takes about two minutes.

# %%
#@title Install pinned packages
# The boosted model gives slightly different probabilities across scikit-learn releases, so the
# notebook pins the release used for the report. pypdf reads the City's market report.
import importlib.metadata, subprocess, sys

PINS = {"scikit-learn": "1.6.1", "pypdf": "7.2.0"}


def installed(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


needed = [f"{name}=={version}" for name, version in PINS.items() if installed(name) != version]
if needed:
    assert "sklearn" not in sys.modules, "Restart the runtime, then choose Run all again."
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *needed], check=True)

# %%
#@title Settings and download helpers
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json, logging, re, time, zipfile

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from IPython.display import display
from pypdf import PdfReader
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

AS_OF = pd.Timestamp("2026-11-30")
FORECAST_MONTH = AS_OF + pd.offsets.MonthBegin(1)        # December 2026
CUTOFF = f"{AS_OF:%Y-%m-%d}T23:59:59"
SEED = 6295
# The City's district tags and the names the Main Street program uses.
DISTRICTS = {
    "Audubon Park Garden District": "Audubon Park Garden District", "City District": "City District",
    "College Park": "College Park", "Curry Ford West": "Curry Ford West",
    "Gateway Orlando": "Gateway District", "Ivanhoe Village": "Ivanhoe Village",
    "Mills 50": "Mills 50 District", "Parramore": "Parramore District", "SoDo": "SoDo District",
    "The Milk District": "The Milk District", "Thornton Park District": "Thornton Park District",
    "West Lakes": "West Lakes District",
}
IN_DISTRICTS = "(" + ", ".join(f"'{tag}'" for tag in DISTRICTS) + ")"
pd.set_option("display.max_columns", 40)

CACHE = Path("api_cache")
CACHE.mkdir(exist_ok=True)
HTTP = requests.Session()
HTTP.headers["User-Agent"] = "URP6295 Orlando Main Street vacancy course project"


def fetch_json(url, params, tries=5):
    """GET JSON, retrying dropped connections, rate limits, server errors and ArcGIS error bodies."""
    for attempt in range(tries):
        try:
            response = HTTP.get(url, params=params, timeout=(10, 180))
            if response.status_code == 429 or response.status_code >= 500:
                raise requests.ConnectionError(f"HTTP {response.status_code}")
            response.raise_for_status()                      # other 4xx errors are mistakes: fail at once
            body = response.json()
            if isinstance(body, dict) and "error" in body:    # ArcGIS reports errors inside a 200 reply
                raise requests.ConnectionError(body["error"])
            return body
        except requests.ConnectionError:
            if attempt == tries - 1:
                raise
            time.sleep(float(getattr(locals().get("response"), "headers", {}).get("Retry-After", 2 ** attempt)))


def cache_file(name, params):
    key = sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]
    return CACHE / f"{name}-{key}.parquet"


def socrata(dataset, columns, where, page=50_000):
    """Every row of a City open-data table that matches `where`, with only the named columns."""
    url = f"https://data.cityoforlando.net/resource/{dataset}.json"
    params = {"$select": ", ".join(columns), "$where": where, "$order": ":id"}
    path = cache_file(dataset, params)
    if not path.exists():
        expected = int(fetch_json(url, {"$select": "count(*) AS n", "$where": where})[0]["n"])
        pages = []
        while sum(map(len, pages)) < expected:
            batch = fetch_json(url, {**params, "$limit": page, "$offset": sum(map(len, pages))})
            if not batch:
                break
            pages.append(pd.DataFrame(batch, columns=columns))
        frame = pd.concat(pages, ignore_index=True)
        assert len(frame) == expected, f"{dataset}: downloaded {len(frame):,} of {expected:,} rows; run again"
        frame.to_parquet(path)
    return pd.read_parquet(path)


def arcgis(service, where="1=1", fields="*", bbox=None, page=1000):
    """Every feature of a City ArcGIS layer as a GeoDataFrame in longitude and latitude."""
    url = f"https://services5.arcgis.com/mMuoPCaIYD4wEgDl/ArcGIS/rest/services/{service}/FeatureServer/0/query"
    params = {"where": where, "outFields": fields, "outSR": 4326, "f": "geojson", "orderByFields": "OBJECTID"}
    if bbox is not None:
        params.update(geometry=",".join(map(str, bbox)), geometryType="esriGeometryEnvelope",
                      inSR=4326, spatialRel="esriSpatialRelIntersects")
    path = cache_file(service, params)
    if not path.exists():
        features = []
        while True:
            body = fetch_json(url, {**params, "resultOffset": len(features), "resultRecordCount": page})
            features += body["features"]
            if not body.get("properties", {}).get("exceededTransferLimit"):
                break
        gpd.GeoDataFrame.from_features(features, crs=4326).to_parquet(path)
    return gpd.read_parquet(path)


def to_day(values):
    return pd.to_datetime(values.fillna("").str[:10], errors="coerce")


def month_of(dates):
    return dates.dt.to_period("M").dt.to_timestamp()


def show(frame, title, rows=5):
    """Print the size of a table and display its first rows."""
    print(f"{title}: {len(frame):,} rows × {frame.shape[1]} columns")
    display(frame.head(rows))

# %% [markdown]
# ## 1. Load each source
#
# Each cell downloads one table, keeps only the columns the analysis needs, and shows the first rows. No owner names, phone numbers or e-mail addresses are requested.
#
# ### Main Street district boundaries
# City ArcGIS layer `OrlandoMainStreetProgram`. One row is one district; Parramore's two polygons are merged.

# %%
boundaries = arcgis("OrlandoMainStreetProgram", fields="BUISNESSNE")
boundaries = (boundaries.assign(district=boundaries.BUISNESSNE.map(DISTRICTS))
              .dissolve("district", as_index=False)[["district", "geometry"]])
assert len(boundaries) == 12 and boundaries.district.notna().all()
show(boundaries, "Main Street districts", 12)

# %% [markdown]
# ### Business tax receipts
# City open data `7388-4re5`. One row is one license line on a receipt case; a case can carry several license types. The cutoff is applied in the cleaning step, because the `received_date` field is reset at each renewal and does not say when a business first appeared.

# %%
RECEIPT_COLUMNS = ["case_number", "main_street_district_name", "license_category", "license_type",
                   "business_address", "business_open_date", "business_close_date"]
receipts = socrata("7388-4re5", RECEIPT_COLUMNS, f"main_street_district_name in {IN_DISTRICTS}")
show(receipts, "Receipt license lines")

# %% [markdown]
# ### Permit applications
# City open data `ryhf-m453`. One row is one permit application the City processed by the cutoff. Applications with no processed date are left out.

# %%
PERMIT_COLUMNS = ["mainstreet_district", "application_type", "worktype", "permit_address", "processed_date",
                  "issue_permit_date"]
permits = socrata("ryhf-m453", PERMIT_COLUMNS, f"mainstreet_district in {IN_DISTRICTS} and processed_date <= '{CUTOFF}'")
show(permits, "Permit applications")

# %% [markdown]
# ### Code enforcement cases
# City open data `k6e8-nw6w`. One row is one case record opened by the cutoff.

# %%
CODE_COLUMNS = ["apno", "mainst_descript", "casedt", "derived_address"]
code_cases = socrata("k6e8-nw6w", CODE_COLUMNS, f"mainst_descript in {IN_DISTRICTS} and casedt <= '{CUTOFF}'")
show(code_cases, "Code enforcement cases")

# %% [markdown]
# ### Commercial and office buildings, with zoning
# City ArcGIS layers `OrlandoExistingLandUse` and `OrlandoLUZoning`. One row is one building use point. I keep commercial (subtype 4) and office (subtype 3) uses inside a Main Street boundary, and give each point the zone it falls in. These are the storefront buildings.

# %%
land_use = arcgis("OrlandoExistingLandUse", "SubTypeCode in (3, 4)", "IssuedAddress,DomainCodeTX")
zoning = arcgis("OrlandoLUZoning", fields="Zoning", bbox=boundaries.total_bounds)
zoning = zoning.assign(area=zoning.to_crs(2236).area).sort_values("area")   # smallest zone wins where zones overlap
buildings = (gpd.sjoin(land_use, boundaries, predicate="within").drop(columns="index_right")
             .sjoin(zoning[["Zoning", "geometry"]], how="left", predicate="intersects"))
buildings = buildings.loc[~buildings.index.duplicated()].drop(columns="index_right")
show(buildings, "Commercial and office use points inside the districts")

# %% [markdown]
# ## 2. Clean
#
# ### Receipt cases on November 30
# A case can carry several license lines. I drop exact duplicate lines, collapse the rest to one row per case, and drop cases whose lines disagree on district, address or dates. A closure dated after the cutoff is ignored, so each case is shown as it stood on November 30.

# %%
def receipt_cases(raw, as_of=AS_OF):
    """One row per receipt case, as the records stood on `as_of`, plus an audit of what was dropped."""
    lines = raw.drop_duplicates().reset_index(drop=True)
    lines = lines.assign(case_number=lines.case_number.fillna("").str.strip().str.upper(),
                         district=lines.main_street_district_name.map(DISTRICTS),
                         opened=to_day(lines.business_open_date), closed=to_day(lines.business_close_date))
    lines.loc[lines.closed.gt(as_of), "closed"] = pd.NaT               # not yet known at the cutoff
    lines = lines.loc[lines.case_number.ne("") & lines.district.notna()]
    by_case = lines.groupby("case_number")
    disagree = by_case[["district", "business_address", "opened", "closed"]].nunique().gt(1).any(axis=1)
    cases = by_case.agg(district=("district", "first"), address=("business_address", "first"),
                        opened=("opened", "first"), closed=("closed", "first"))
    opened_ok, closed_early = cases.opened.le(as_of), cases.closed.lt(cases.opened)
    audit = pd.Series({"license lines": len(lines), "cases": len(cases),
                       "dropped: lines disagree": int(disagree.sum()),
                       "dropped: no opening date or opened after the cutoff": int((~disagree & ~opened_ok).sum()),
                       "dropped: closed before opening": int((~disagree & opened_ok & closed_early).sum()),
                       "cases kept": int((~disagree & opened_ok & ~closed_early).sum())})
    return lines, cases.loc[~disagree & opened_ok & ~closed_early].copy(), audit


lines, cases, audit = receipt_cases(receipts)
display(audit.rename("count").to_frame())
show(cases.reset_index(), "Receipt cases")

# %% [markdown]
# ### Map license types to industries
# The City's license category and type map to a 2022 NAICS sector. A case gets a sector when every license line that maps to a sector maps to the same one; otherwise it is Unclassified. Cases made up only of individual professional licenses (a manicurist or an attorney, for example) are flagged, because they are people rather than storefront businesses.

# %%
SECTORS = {"23": "Construction", "31-33": "Manufacturing", "42": "Wholesale Trade", "44-45": "Retail Trade",
           "48-49": "Transportation and Warehousing", "51": "Information", "52": "Finance and Insurance",
           "53": "Real Estate and Rental and Leasing", "54": "Professional, Scientific, and Technical Services",
           "56": "Administrative and Support Services", "61": "Educational Services",
           "62": "Health Care and Social Assistance", "71": "Arts, Entertainment, and Recreation",
           "72": "Accommodation and Food Services", "81": "Other Services (except Public Administration)"}
BY_CATEGORY = {"CONTRA": "23", "MANUFA": "31-33", "DISTRI": "42", "PAWNBR": "52", "WARHSE": "48-49",
               "INSURE": "52", "JAN SER": "56", "JANSER": "56", "EXTERM": "56", "SCHOOL": "61", "INSTRU": "61",
               "CHILDC": "62", "THEATR": "71", "DANCEH": "71", "RESTAU": "72", "CATERE": "72", "PARLOR": "81",
               "TANNSL": "81", "MANICU": "81", "LAUNDR": "81", "WRECKR": "48-49", "SPIRIT": "81"}
BY_TYPE = {
    "PROFES": {**dict.fromkeys(["ATTORNEY", "ENGINEER", "CPA", "ARCHITECT", "CIVIL ENGINEER", "INTERIOR DESIGNER",
                                "VETERINARIAN", "LAND SURVEYOR", "GEOLOGIST"], "54"),
               **dict.fromkeys(["MEDICAL PHYSICIAN", "NURSE PRACTITIONER", "PHYSICIANS ASSIST", "CHIROPRACTOR",
                                "DENTIST", "MENTAL HEALTH COUN", "PHYSICAL THERAPIST", "ACUPUNCTURE",
                                "OCCUPATION THERAPY", "PSYCHOLOGIST", "CLINICAL SOCIAL WO", "PATHOLOGIST",
                                "OPTOMETRIST", "PODIATRISTS", "AUDIOLOGIST", "MARRIAGE/FAM THERA",
                                "RESPIRATORY THERAP"], "62"),
               "REAL ESTATE BROKER": "53", "REAL ESTATE APPRAI": "53", "MORTGAGE BROKER": "52"},
    "SERREP": {"AUTO SERV/REPAIR": "81", "TATTOO PARLOR": "81", "BODY PIERCING": "81", "CAR WASH": "81",
               "ANIMAL GROOMING": "81", "COMP SERV/REPAIR": "81", "TAX PREPAR/RETURNS": "54",
               "SOFTWARE/WEB DESIGN": "54", "COMPUTER PROGRAM": "54", "PROPERTY MANAGE": "53",
               "TRANSPORTATION SVC": "48-49", "EMPLOYMENT SERVICE": "56", "FINANC PLAN/INVEST": "52",
               "MONEY TRANSFER": "52", "ENTERTAINMENT/ARTS": "71"},
    "LODGES": {"HOTEL": "72", "MOTEL": "72", "APARTMENTS": "53"},
    "AUTOMO": {"AUTOMOBILE DEALER": "44-45"},
}
INDIVIDUAL = {"ATTORNEY", "MANICURIST", "FACIAL SPECIALIST", "BARBER", "MEDICAL PHYSICIAN",
              "NURSE PRACTITIONER", "PHYSICIANS ASSIST", "ENGINEER", "MASSAGE THERAPIST"}


def sector_for(category, kind):
    if category in BY_TYPE:
        return BY_TYPE[category].get(kind)
    if category == "MERCNT":
        return ("42" if kind.startswith(("WHOLESALE", "WSALE"))
                else "44-45" if kind.startswith(("RETAIL ", "RTAIL ")) else None)
    if category == "FINANC":
        return None if kind == "AUTO TELLER MACH" else "52"
    return BY_CATEGORY.get(category)


category, kind = lines.license_category.str.strip().str.upper(), lines.license_type.str.strip().str.upper()
mapped = pd.Series([sector_for(c, k) for c, k in zip(category, kind)], index=lines.index)
by_case = mapped.dropna().groupby(lines.case_number)
cases["sector"] = by_case.first().where(by_case.nunique().eq(1)).reindex(cases.index).fillna("Unclassified")
cases["individual_license"] = kind.isin(INDIVIDUAL).groupby(lines.case_number).all().reindex(cases.index)
cases["industry"] = cases.sector.map(SECTORS).fillna("Unclassified")
display(cases.industry.value_counts().rename("cases").to_frame())

# %% [markdown]
# ### Monthly permit and code activity by district
# Permits count by the month the City issued them. Code cases count once per case number, by the month the case opened.

# %%
issued = to_day(permits.issue_permit_date)
permit_months = (permits.assign(district=permits.mainstreet_district.map(DISTRICTS), month=month_of(issued))
                 .loc[issued.le(AS_OF)].groupby(["district", "month"]).size().rename("permits_issued"))
code_first = (code_cases.assign(district=code_cases.mainst_descript.map(DISTRICTS), opened=to_day(code_cases.casedt))
              .sort_values("opened").drop_duplicates("apno"))
code_months = (code_first.groupby(["district", month_of(code_first.opened).rename("month")]).size()
               .rename("code_cases_opened"))
activity = pd.concat([permit_months, code_months], axis=1).fillna(0).astype(int).reset_index()
show(activity.sort_values(["district", "month"]).tail(3), "District-month permit and code counts", 3)

# %% [markdown]
# ### Normalize addresses
# Receipts store the street and suite together, as in `2014 S ORANGE AVE  STE 101, ORLANDO, FL`. I split the suite off, then standardize the street so `2014 S. Orange Avenue` and `2014 S ORANGE AVE` become the same key. Permits, code cases and the land-use layer get the same street key.

# %%
SUFFIX = {"STREET": "ST", "AVENUE": "AVE", "DRIVE": "DR", "BOULEVARD": "BLVD", "ROAD": "RD", "COURT": "CT",
          "CIRCLE": "CIR", "LANE": "LN", "PLACE": "PL", "PARKWAY": "PKWY", "TERRACE": "TER", "TRAIL": "TRL"}
SUFFIX_WORD = re.compile(r"\b(" + "|".join(SUFFIX) + r")\b")


def street_key(values):
    text = values.fillna("").str.upper().str.replace(r"[.,#]", " ", regex=True).str.split().str.join(" ")
    return text.str.replace(SUFFIX_WORD, lambda match: SUFFIX[match[1]], regex=True)


parts = cases.address.str.upper().str.extract(r"^\s*(?P<street>.*?)(?:\s{2,}(?P<unit>[^,]*?))?\s*,[^,]*,\s*FL\s*$")
inline = parts.street.str.extract(r"^(?P<street>.*?)\s+(?:STE|SUITE|UNIT)\s*#?\s*(?P<unit>\S+)$")  # one-space suites
parts = inline.combine_first(parts)
cases["street"] = street_key(parts.street.fillna(cases.address))
cases["unit"] = (parts.unit.fillna("").str.replace(r"^(?:STE|SUITE|UNIT)?\s*#?\s*", "", regex=True)
                 .str.replace(r"\s+", " ", regex=True).str.strip())
buildings["street"] = street_key(buildings.IssuedAddress)
building_table = (buildings.loc[buildings.street.ne("")].groupby("street")
                  .agg(uses=("DomainCodeTX", lambda s: ", ".join(sorted(set(s.dropna())))), zoning=("Zoning", "first"))
                  .reset_index())
show(building_table, "Commercial and office buildings")

# %% [markdown]
# ## 3. Link receipts to storefront buildings
# A receipt case joins to a building when its street key matches. Each case matches at most one building, so the join cannot multiply rows. Storefront businesses are the matched cases that are not individual licenses. Permits and code cases join to buildings the same way.

# %%
cases = (cases.drop(columns=["uses", "zoning"], errors="ignore").reset_index()
         .merge(building_table, on="street", how="left", validate="many_to_one", indicator="matched")
         .set_index("case_number"))
cases["in_building"] = cases.pop("matched").eq("both")
cases["storefront_business"] = cases.in_building & ~cases.individual_license
match_rates = cases.groupby("district").agg(cases=("in_building", "size"), matched_share=("in_building", "mean"),
                                            storefront_businesses=("storefront_business", "sum"))
display(match_rates.round({"matched_share": 3}))

permit_events = pd.DataFrame({
    "street": street_key(permits.permit_address), "processed": to_day(permits.processed_date),
    "electrical": permits.application_type.eq("Electrical"),
    "sign_or_alcohol": permits.worktype.eq("Sign") | permits.application_type.eq("Alcohol Beverage License")})
print(f"{permit_events.street.isin(building_table.street).sum():,} of {len(permit_events):,} permits are at storefront buildings")

# %% [markdown]
# ## 4. Monthly tables
#
# ### District, industry and month
# For each district, industry and month I count openings, closures and the cases open at the start of the month. November 2026 is treated as still being recorded and December 2026 is the month to forecast, so neither has observed counts. Every feature looks back at least two months.

# %%
MONTHS = pd.date_range("2018-01-01", FORECAST_MONTH, freq="MS")
PENDING = FORECAST_MONTH - pd.offsets.MonthBegin(1)                    # November 2026
CONTEXT = ["exposure", "openings_mean3", "closures_mean3"]


def build_panel(cases):
    classified = cases.loc[cases.sector.ne("Unclassified")]
    earlier = MONTHS[0] - pd.offsets.MonthBegin(1)                     # one bucket for all earlier history
    counted = lambda dates, name: classified.groupby(
        ["district", "sector", month_of(dates).clip(lower=earlier).rename("month")]).size().rename(name)
    panel_index = pd.MultiIndex.from_product([sorted(set(DISTRICTS.values())), sorted(SECTORS), [earlier, *MONTHS]],
                                             names=["district", "sector", "month"])
    panel = pd.concat([counted(classified.opened, "openings"), counted(classified.closed, "closures")], axis=1)
    panel = panel.reindex(panel_index).fillna(0)
    total = panel.groupby(level=["district", "sector"]).cumsum()
    panel["open_at_start"] = (total.openings - panel.openings) - (total.closures - panel.closures)
    panel = panel.reset_index().query("month >= @MONTHS[0]").merge(activity, on=["district", "month"], how="left")
    panel[["permits_issued", "code_cases_opened"]] = panel[["permits_issued", "code_cases_opened"]].fillna(0)
    panel.loc[panel.month.ge(PENDING), ["openings", "closures"]] = np.nan
    by = panel.groupby(["district", "sector"], sort=False)
    panel["exposure"] = by.open_at_start.shift(2)
    for column in ["openings", "closures"]:
        panel[f"{column}_mean3"] = by[column].transform(lambda s: s.shift(2).rolling(3).mean())
    panel["permits_lag2"], panel["code_lag2"] = by.permits_issued.shift(2), by.code_cases_opened.shift(2)
    angle = (panel.month.dt.month - 1) * 2 * np.pi / 12
    panel["month_sin"], panel["month_cos"] = np.sin(angle), np.cos(angle)
    return panel


panel = build_panel(cases)
show(panel.query("district == 'College Park' and sector == '72'").tail(4), "District-industry-month panel")

# %% [markdown]
# ### One row per storefront business and month
# The Closure Risk model follows each storefront business from the month after it opened until the month it closed or the forecast month. The target is whether its closure is dated in that month. November 2026 is left out because its closures are still being recorded. Besides district and industry trends, each row knows what has been happening at its own building: storefront closures and openings over the past year and permits over the past three months, all lagged two months.

# %%
BUILDING = ["building_closures_12m", "building_openings_12m", "building_permits_3m"]


def month_number(dates):
    return dates.dt.year * 12 + dates.dt.month - 1


def trailing(events, months):
    """For each building and month, the events in the `months` months that ended two months earlier."""
    counts = events.groupby(["street", "month"]).size()
    shifted = [counts.rename(lag).reset_index().assign(month=lambda f, lag=lag: f.month + pd.DateOffset(months=lag))
               .set_index(["street", "month"])[lag] for lag in range(2, 2 + months)]
    return pd.concat(shifted).groupby(level=["street", "month"]).sum()


def building_activity(cases):
    stores = cases.loc[cases.storefront_business]
    closed = stores.dropna(subset=["closed"])
    return pd.concat([
        trailing(closed.assign(month=month_of(closed.closed)), 12).rename(BUILDING[0]),
        trailing(stores.assign(month=month_of(stores.opened)), 12).rename(BUILDING[1]),
        trailing(permit_events.assign(month=month_of(permit_events.processed)), 3).rename(BUILDING[2])], axis=1)


def build_business_months(cases, panel, forecast_month=FORECAST_MONTH):
    tracked = cases.loc[cases.storefront_business].reset_index()
    first = month_number((month_of(tracked.opened) + pd.offsets.MonthBegin(1)).clip(lower=pd.Timestamp("2019-01-01")))
    last = month_number(month_of(tracked.closed).fillna(forecast_month))
    rows = tracked.loc[tracked.index.repeat((last - first + 1).clip(lower=0)),
                       ["case_number", "district", "sector", "street", "opened", "closed"]]
    n = first.loc[rows.index].to_numpy() + rows.groupby(level=0).cumcount().to_numpy()
    rows = rows.reset_index(drop=True).assign(month=pd.to_datetime(pd.DataFrame({"year": n // 12, "month": n % 12 + 1, "day": 1})))
    rows = rows.loc[rows.month.ne(forecast_month - pd.offsets.MonthBegin(1))]
    rows["closed_this_month"] = rows.month.eq(month_of(rows.closed)).astype(float).where(rows.month.ne(forecast_month))
    rows["tenure_months"] = ((rows.month - rows.opened).dt.days / 30.44).round()
    rows["log_tenure"] = np.log1p(rows.tenure_months.clip(lower=0))
    rows["calendar_month"] = rows.month.dt.month.astype(str)
    rows = rows.merge(panel[["district", "sector", "month", *CONTEXT]], on=["district", "sector", "month"],
                      how="left", validate="many_to_one")
    rows["sector_history"] = rows.exposure.notna().astype(int)
    rows[CONTEXT] = rows[CONTEXT].fillna(0)
    rows = rows.merge(building_activity(cases).reset_index(), on=["street", "month"], how="left", validate="many_to_one")
    rows[BUILDING] = np.log1p(rows[BUILDING].fillna(0))
    return rows


business_months = build_business_months(cases, panel)
show(business_months.tail(3), "Business months")

# %% [markdown]
# ## 5. How the models are chosen
# Each output has a simple baseline and one or two models. Every method is fit on earlier data and scored on later data it has not seen: a **validation** year chooses the method, and a later **holdout** period tests it. The chosen method is released only if it beats the baseline's log loss on the holdout and, for yes-or-no outcomes, its average prediction is within 0.8–1.25 times what actually happened. The released forecast is refit on every month or replay whose outcome is known.

# %%
def logistic(categorical, numeric):
    encode = ColumnTransformer([("category", OneHotEncoder(handle_unknown="ignore"), categorical),
                                ("number", StandardScaler(), numeric)])
    return make_pipeline(encode, LogisticRegression(max_iter=1000))


def binary_checks(label, methods):
    def evaluate(rows):
        checks = pd.DataFrame({m: {"log_loss": log_loss(rows[label], rows[m], labels=[0, 1]),
                                   "brier": brier_score_loss(rows[label], rows[m]),
                                   "roc_auc": roc_auc_score(rows[label], rows[m]),
                                   "mean_prediction": rows[m].mean(), "observed_rate": rows[label].mean()}
                               for m in methods}).T
        return checks.assign(observed_to_predicted=checks.observed_rate / checks.mean_prediction)
    return evaluate


def contest(history, future, date, windows, score, evaluate, methods):
    """Fit and score every method in each window, choose on validation, gate on the holdout.

    Returns the forecast rows, a table of checks and the scored holdout rows."""
    scored = {}
    for stage, (fit_before, start, end) in windows.items():
        rows = future if start is None else history.loc[history[date].ge(start) & history[date].lt(end)]
        scored[stage] = score(history.loc[history[date].lt(fit_before)], rows.copy())
    checks = evaluate(scored["holdout"]).join(evaluate(scored["validation"])[["log_loss"]], rsuffix="_validation")
    chosen = checks.log_loss_validation.idxmin()
    passed = checks.log_loss[chosen] <= checks.log_loss[methods[0]]
    if "observed_to_predicted" in checks:
        passed = passed and 0.8 <= checks.observed_to_predicted[chosen] <= 1.25
    checks["selected"], checks["released"] = checks.index == chosen, (checks.index == chosen) & passed
    forecast = scored["forecast"]
    forecast["prediction"] = forecast[chosen] if passed else np.nan
    return forecast, checks.rename_axis("method").reset_index(), scored["holdout"]

# %% [markdown]
# ## 6. Closure Risk · Which businesses could report a closure next month?
# The baseline gives every business the citywide closure rate of the latest 12 months. Smoothed district-industry risk pulls each small group toward that rate. The logistic model adds tenure, season, recent district activity and activity at the business's own building. The blended model averages the logistic model with boosted trees, which can pick up interactions such as a long-running business in a building that is emptying out. Closure rates have been rising, so each model is shifted until its average over the latest 12 months matches what happened. 2025 chooses the method, January–October 2026 is the holdout, and December is forecast from every month through October.

# %%
RISK = ["Citywide recent risk", "Smoothed district-industry risk", "Logistic risk model",
           "Blended logistic and boosted model"]
RISK_CATEGORICAL = ["district", "sector", "calendar_month"]
RISK_NUMERIC = ["log_tenure", *CONTEXT, "sector_history", *BUILDING]


class BoostedRisk:
    """Boosted trees on the same features, with district, industry and month as categories."""
    def fit(self, frame, label):
        self.levels = {c: sorted(frame[c].unique()) for c in RISK_CATEGORICAL}
        self.model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=4,
                                                    min_samples_leaf=200, l2_regularization=1.0,
                                                    categorical_features=list(range(3)), random_state=SEED)
        self.model.fit(self.matrix(frame), label)
        return self

    def matrix(self, frame):
        codes = {c: pd.Categorical(frame[c], categories=self.levels[c]).codes for c in RISK_CATEGORICAL}
        return pd.DataFrame(codes, index=frame.index).join(frame[RISK_NUMERIC])

    def predict_proba(self, frame):
        return self.model.predict_proba(self.matrix(frame))


def recalibrated(model, recent, rows, features, label):
    """Shift the log-odds so the mean prediction over `recent` equals its observed rate. Ranking is unchanged."""
    score = lambda frame: logit(np.clip(model.predict_proba(frame[features])[:, 1], 1e-6, 1 - 1e-6))
    base = score(recent)
    shift = brentq(lambda s: expit(base + s).mean() - recent[label].mean(), -10, 10, xtol=1e-12)
    return expit(score(rows) + shift)


def score_risk(fit, rows):
    recent = fit.loc[fit.month.gt(fit.month.max() - pd.DateOffset(months=12))]
    level, overall = recent.closed_this_month.mean(), fit.closed_this_month.mean()
    groups = fit.groupby(["district", "sector"]).closed_this_month.agg(["sum", "size"])
    smoothed = (groups["sum"] + 100 * overall) / (groups["size"] + 100) * level / overall
    features, label = RISK_CATEGORICAL + RISK_NUMERIC, fit.closed_this_month.astype(int)
    linear = logistic(RISK_CATEGORICAL, RISK_NUMERIC).fit(fit[features], label)
    boosted = BoostedRisk().fit(fit, label)
    rows[RISK[0]] = level
    rows[RISK[1]] = pd.MultiIndex.from_frame(rows[["district", "sector"]]).map(smoothed).fillna(level)
    rows[RISK[2]] = recalibrated(linear, recent, rows, features, "closed_this_month")
    rows[RISK[3]] = (rows[RISK[2]] + recalibrated(boosted, recent, rows, features, "closed_this_month")) / 2
    return rows


def run_risk(frame, forecast_month):
    labeled = frame.dropna(subset=["closed_this_month"])
    windows = {"validation": ("2025-01-01", "2025-01-01", "2026-01-01"),
               "holdout": ("2026-01-01", "2026-01-01", forecast_month),
               "forecast": (forecast_month - pd.offsets.MonthBegin(1), None, None)}
    return contest(labeled, frame.loc[frame.month.eq(forecast_month)], "month", windows, score_risk,
                   binary_checks("closed_this_month", RISK), RISK)


risk, risk_checks, risk_holdout = run_risk(business_months, FORECAST_MONTH)
display(risk_checks.round(4))
# Case numbers link to owner names in the public dataset, so the shared table uses a plain row number.
risk = (risk.rename(columns={"prediction": "closure_probability"})
           .sort_values(["district", "closure_probability"], ascending=[True, False]))
risk.insert(0, "business", np.arange(1, len(risk) + 1))
risk = risk[["business", "district", "sector", "tenure_months", "closure_probability"]]
show(risk, "December 2026 closure risk for open storefront businesses")

# %% [markdown]
# ## 7. Opening Mix · What kind of business is likely to open next?
# If the City's next recorded opening in a district has a known industry, how likely is each industry? Three forecasts compete: the citywide mix, a smoothed district mix, and a boosted Poisson model of openings that also sees supply, closures, permits, code cases and season. Probabilities are scaled to total 100% in each district. Log loss, weighted by the openings that actually happened, scores them; the selected method must beat the citywide mix on the 2026 holdout.

# %%
MIX = ["Citywide historical mix", "Smoothed district mix", "Boosted supply and demand"]
MIX_FEATURES = ["sector_id", "district_id", "openings_mean3", "exposure", "closures_mean3", "permits_lag2",
                   "code_lag2", "month_sin", "month_cos", "supply_share", "opening_share", "share_gap"]


def with_shares(panel):
    within = panel.groupby(["district", "month"])
    supply = panel.exposure / within.exposure.transform("sum").replace(0, np.nan)
    opening = panel.openings_mean3 / within.openings_mean3.transform("sum").replace(0, np.nan)
    return panel.assign(supply_share=supply, opening_share=opening, share_gap=opening - supply,
                        sector_id=pd.Categorical(panel.sector).codes, district_id=pd.Categorical(panel.district).codes)


def score_opening_mix(fit, rows):
    city = fit.groupby("sector").openings.sum().add(1)
    rows[MIX[0]] = rows.sector.map(city / city.sum())
    rows[MIX[1]] = 3 * rows.openings_mean3.fillna(0) + 10 * rows[MIX[0]]
    model = HistGradientBoostingRegressor(loss="poisson", categorical_features=[0, 1], max_iter=100,
                                          max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED)
    rows[MIX[2]] = model.fit(fit[MIX_FEATURES], fit.openings).predict(rows[MIX_FEATURES]).clip(1e-8)
    rows[MIX] = rows[MIX].div(rows.groupby(["district", "month"])[MIX].transform("sum"))
    return rows


def opening_mix_checks(rows):
    loss = {m: float(np.average(-np.log(rows[m]), weights=rows.openings)) for m in MIX}
    return pd.DataFrame({"log_loss": loss, "holdout_openings": int(rows.openings.sum())})


def run_opening_mix(panel, forecast_month):
    frame = with_shares(panel)
    observed = frame.loc[frame.month.ge("2019-01-01") & frame.openings.notna()]
    windows = {"validation": ("2025-01-01", "2025-01-01", "2026-01-01"),
               "holdout": ("2026-01-01", "2026-01-01", forecast_month),
               "forecast": (forecast_month - pd.offsets.MonthBegin(1), None, None)}
    return contest(observed, frame.loc[frame.month.eq(forecast_month)], "month", windows, score_opening_mix,
                   opening_mix_checks, MIX)


mix, mix_checks, mix_holdout = run_opening_mix(panel, FORECAST_MONTH)
display(mix_checks.round(4))
opening_mix = (mix.assign(industry=mix.sector.map(SECTORS), probability=mix.prediction)
          [["district", "sector", "industry", "probability"]]
          .sort_values(["district", "probability"], ascending=[True, False]))
opening_mix["rank"] = opening_mix.groupby("district").cumcount() + 1
show(opening_mix.query("district == 'College Park'"), "December 2026 opening mix, College Park", 6)

# %% [markdown]
# ### Do new businesses last a year?
# A useful Opening Mix forecast would also say which industries tend to survive. For every classified case opened since 2018, I check whether its closure is dated within 12 months. Closures can be filed late, so every opening gets 14 more months of follow-up before it counts. Continuity is released only if smoothed industry history beats simply predicting the training average on the holdout.

# %%
FOLLOW_UP = pd.DateOffset(months=14)
cohort = cases.loc[cases.sector.ne("Unclassified") & cases.opened.ge("2018-01-01")].copy()
cohort["anniversary"] = cohort.opened + pd.DateOffset(years=1)
cohort = cohort.loc[cohort.anniversary + FOLLOW_UP <= AS_OF]
cohort["lasted_a_year"] = (~cohort.closed.le(cohort.anniversary)).astype(int)
train_cohort = cohort.loc[cohort.anniversary.lt("2023-01-01")]
test_cohort = cohort.loc[cohort.opened.ge("2024-01-01")]
average = train_cohort.lasted_a_year.mean()
industry_history = train_cohort.groupby("sector").lasted_a_year.agg(["sum", "size"])
smoothed = (industry_history["sum"] + 20 * average) / (industry_history["size"] + 20)
continuity_checks = pd.DataFrame({
    "method": ["Training average", "Smoothed industry history"],
    "holdout_brier": [brier_score_loss(test_cohort.lasted_a_year, np.repeat(average, len(test_cohort))),
                      brier_score_loss(test_cohort.lasted_a_year, test_cohort.sector.map(smoothed).fillna(average))],
    "holdout_cases": len(test_cohort), "holdout_share_lasting": test_cohort.lasted_a_year.mean()})
continuity_released = continuity_checks.holdout_brier.iloc[1] < continuity_checks.holdout_brier.iloc[0]
display(continuity_checks.round(4))
print("Continuity probabilities", "released" if continuity_released else "held: no skill over the training average")

# %% [markdown]
# ## 8. Vacancy Screen · Which storefronts should a manager check?
#
# For any date I can rebuild each commercial building's history from the receipts' opening and closing dates: which storefront businesses were open and when the last one closed. A building is a **candidate** when every storefront business on record there has closed, the last one within the previous two years. Suite numbers on receipts are too inconsistent to follow one suite, so a partly empty building with other tenants open is not flagged.
#
# The Vacancy Screen estimates the chance that a candidate has **no new storefront business opening in the next six months**. I replay every quarter-end from 2019, keeping only businesses opened by that date and closures dated by it. The dataset does not record when a closure was entered, so a closure filed late is treated as known on its date. The last replay is 18 months before the cutoff, which leaves a year for late receipts to arrive. Recent permits at the building, especially electrical, sign and alcohol-license permits, are a sign that a new tenant is fitting out.

# %%
storefronts = cases.loc[cases.storefront_business, ["district", "street", "unit", "sector", "opened", "closed",
                                                     "uses", "zoning"]].copy()
HORIZON = pd.DateOffset(months=6)
EMPTY_BANDS = [0, 3, 6, 12, 25]


def building_snapshot(date, frame=storefronts):
    """Candidate buildings as the records stood on `date`, with the features the Vacancy Screen uses."""
    known = frame.loc[frame.opened.le(date)]
    known = known.assign(open_now=~known.closed.le(date), closed_on=known.closed.where(known.closed.le(date)))
    last = known.sort_values("closed_on").groupby("street").last()
    summary = known.groupby("street").agg(open_now=("open_now", "sum"), past_businesses=("opened", "size"),
                                          suites=("unit", "nunique"))
    candidates = summary.join(last[["district", "sector", "uses", "zoning", "opened", "closed_on"]])
    candidates = candidates.loc[candidates.open_now.eq(0) & candidates.closed_on.ge(date - pd.DateOffset(years=2))].copy()
    recent = permit_events.loc[permit_events.processed.between(date - pd.DateOffset(months=3), date)]
    count = lambda events: events.groupby("street").size().reindex(candidates.index).fillna(0)
    candidates["months_empty"] = (date - candidates.closed_on).dt.days / 30.44
    candidates["band"] = pd.cut(candidates.months_empty, EMPTY_BANDS, include_lowest=True)
    candidates["permits_3m"] = count(recent)
    candidates["electrical_permit"] = count(recent.loc[recent.electrical]).gt(0).astype(int)
    candidates["sign_or_alcohol_permit"] = count(recent.loc[recent.sign_or_alcohol]).gt(0).astype(int)
    candidates["log_months_empty"] = np.log1p(candidates.months_empty)
    candidates["log_permits_3m"] = np.log1p(candidates.permits_3m)
    return candidates.drop(columns=["open_now", "opened"]).reset_index().assign(snapshot=date)


def still_empty(candidates, date, frame=storefronts):
    """1 if no storefront business opened at the building in the six months after `date`."""
    refilled = frame.loc[frame.opened.gt(date) & frame.opened.le(date + HORIZON), "street"]
    return (~candidates.street.isin(refilled)).astype(int)


snapshot_dates = pd.date_range("2019-12-31", AS_OF - pd.DateOffset(months=18), freq="QE")
replays = pd.concat([building_snapshot(d).pipe(lambda c, d=d: c.assign(still_empty=still_empty(c, d)))
                     for d in snapshot_dates], ignore_index=True)
current = building_snapshot(AS_OF)
show(replays, "Replayed candidate buildings with what happened next")

# %% [markdown]
# ### Train and test the Vacancy Screen
# July 2023–June 2024 chooses the method and July 2024–March 2025 is the holdout. Each fit uses only replays whose six months had ended before the first scored replay. The baseline is the historical share still empty for buildings that had been empty about as long. The model is deliberately small: how long the building has been empty and its permits over the last three months. Larger models with district, industry and building history ranked a little better in training but scored worse on validation.

# %%
SCREEN = ["Share still empty by months empty", "Permit-signal model"]
SCREEN_FEATURES = ["log_months_empty", "log_permits_3m", "electrical_permit", "sign_or_alcohol_permit"]


def score_screen(fit, rows):
    rows[SCREEN[0]] = rows.band.map(fit.groupby("band", observed=False).still_empty.mean()).astype(float)
    rows[SCREEN[0]] = rows[SCREEN[0]].fillna(fit.still_empty.mean())
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    rows[SCREEN[1]] = model.fit(fit[SCREEN_FEATURES], fit.still_empty).predict_proba(rows[SCREEN_FEATURES])[:, 1]
    return rows


windows = {"validation": ("2023-01-01", "2023-07-01", "2024-07-01"),          # fit replays end six months
           "holdout": ("2024-01-01", "2024-07-01", "2025-04-01"),             # before the first scored one
           "forecast": (AS_OF, None, None)}
screen, screen_checks, screen_holdout = contest(replays, current, "snapshot", windows, score_screen,
                                binary_checks("still_empty", SCREEN), SCREEN)
display(screen_checks.round(4))
screen = (screen.rename(columns={"prediction": "chance_still_empty"})
          [["district", "street", "uses", "zoning", "sector", "closed_on", "months_empty", "past_businesses",
            "permits_3m", "chance_still_empty"]]
          .sort_values(["district", "chance_still_empty", "months_empty"], ascending=[True, False, True]))
screen["priority"] = screen.groupby("district").cumcount() + 1
show(screen, "Storefront review list on November 30, 2026")

# %% [markdown]
# ### Worked example: College Park's top building
# The building is picked by rule (first on College Park's list), not by hand. Its storefront history and recent permits show where the score comes from.

# %%
example = screen.query("district == 'College Park'").iloc[0]
print(f"{example.street} ({example.zoning}): last storefront business closed {example.closed_on:%B %d, %Y}, "
      f"{example.months_empty:.0f} months before the cutoff; {example.chance_still_empty:.0%} chance of no new "
      f"opening by May 31, 2027.")
display(storefronts.loc[storefronts.street.eq(example.street), ["unit", "sector", "opened", "closed"]]
        .sort_values("opened").tail(8))
display(permit_events.loc[permit_events.street.eq(example.street)].sort_values("processed").tail(5))

# %% [markdown]
# ## 9. City Market Report context
# The City's November 2024 Market Report is a PDF, not an API. I download it and read each district's 2023 retail vacancy and resident spending shares. The parse is graded before use: the file must be the mapped edition published before the cutoff, all 12 districts must parse, and each district's occupancy and vacancy must add to about 100%. If the download or any check fails, the market columns are left blank and everything else still runs.

# %%
MARKET_URL = ("https://www.orlando.gov/files/sharedassets/public/v/1/departments/edv/business-development/"
              "city-of-orlando-market-report_final_november-2024.pdf")
MARKET_EDITION = "0fb4a0db4ed9d08d42045eedf8476f47a5ff2f10be5ec2bb863d7516d964f790"   # November 2024
MARKET_PAGES = {"Audubon Park Garden District": (26, 27), "City District": (30, 32), "College Park": (36, 38),
                "Curry Ford West": (42, 44), "Gateway District": (48, 50), "Ivanhoe Village": (54, 56),
                "The Milk District": (60, 62), "Mills 50 District": (66, 68), "SoDo District": (72, 74),
                "Thornton Park District": (78, 80), "West Lakes District": (84, 86), "Parramore District": (90, 92)}
SPENDING = re.compile(r"with ([\d.]+)% allocated to housing, ([\d.]+)% to retail goods, ([\d.]+)% to food .*?, "
                      r"([\d.]+)% to health care, and ([\d.]+)% to entertainment and recreation", re.I)
SHARES = ["housing_pct", "retail_goods_pct", "food_pct", "health_care_pct", "entertainment_pct"]


def number(token):
    return float(token.replace(",", "").replace("%", "")) if token and token[0].isdigit() else np.nan


def market_report():
    path = CACHE / "market-report-2024.pdf"
    if not path.exists():
        partial = path.with_suffix(".part")
        with HTTP.get(MARKET_URL, stream=True, timeout=(10, 300)) as response:
            response.raise_for_status()
            with partial.open("wb") as out:
                for chunk in response.iter_content(1 << 20):
                    out.write(chunk)
        partial.replace(path)
    content = path.read_bytes()
    if sha256(content).hexdigest() != MARKET_EDITION:
        path.unlink()                                   # never keep a wrong or truncated file
        raise ValueError("the downloaded file is not the mapped November 2024 edition")
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    pages = PdfReader(BytesIO(content)).pages
    rows = []
    for district, (people, market) in MARKET_PAGES.items():
        table = pages[market - 1].extract_text(extraction_mode="layout")
        table = table.split("MARKET CHARACTERISTICS", 1)[-1].split("Sources:", 1)[0]
        retail = next((re.split(r"\s{2,}", line.strip())[1:] for line in table.splitlines()
                       if re.match(r"^\s*Retail\s{2,}[\d,]+", line)), [None] * 4)
        shares = SPENDING.search(" ".join(pages[people - 1].extract_text(extraction_mode="layout").split()))
        rows.append({"district": district, "retail_inventory_sqft": number(retail[0]),
                     "retail_occupancy_pct": number(retail[2]), "retail_vacancy_pct": number(retail[3]),
                     **dict(zip(SHARES, map(float, shares.groups()) if shares else [np.nan] * 5))})
    return pd.DataFrame(rows)


try:
    market = market_report()
    market_grade = pd.Series({
        "mapped November 2024 edition": True,
        "all 12 districts have retail vacancy": market.retail_vacancy_pct.notna().all(),
        "occupancy + vacancy ≈ 100%": (market.retail_occupancy_pct + market.retail_vacancy_pct).sub(100).abs().lt(0.2).all(),
        "spending shares for districts with residents": market.food_pct.notna().sum() >= 11}, name="passed")
except (requests.RequestException, ValueError, OSError) as error:
    print(f"Market report held: {error}")
    market, market_grade = pd.DataFrame(columns=["district", "retail_vacancy_pct", *SHARES]), \
        pd.Series({"report downloaded and parsed": False}, name="passed")
display(market_grade.to_frame())
market_ok = bool(market_grade.all())
show(market, "2023 district retail market and resident spending" + ("" if market_ok else " (held)"), 12)

SPENDING_FOR = {"72": "food_pct", "44-45": "retail_goods_pct", "62": "health_care_pct", "71": "entertainment_pct"}
if market_ok:
    spend = (market.rename(columns={v: k for k, v in SPENDING_FOR.items()})
             .melt("district", list(SPENDING_FOR), var_name="sector", value_name="resident_spending_share_pct"))
    opening_mix = (opening_mix.merge(market[["district", "retail_vacancy_pct"]], on="district", how="left", validate="many_to_one")
              .merge(spend, on=["district", "sector"], how="left", validate="one_to_one"))
show(opening_mix.query("district == 'College Park'"), "Opening Mix with market context, College Park", 6)

# %% [markdown]
# ## 10. Results across the 12 Main Streets

# %%
leading = opening_mix.loc[opening_mix["rank"].eq(1), ["district", "industry", "probability"]]
overview = (leading.rename(columns={"industry": "leading_opening_type", "probability": "chance"})
            .merge(screen.groupby("district").size().rename("buildings_to_check").reset_index(), how="left")
            .merge(risk.groupby("district").agg(businesses_scored=("closure_probability", "size"),
                                                   mean_closure_risk=("closure_probability", "mean")).reset_index(),
                   how="left"))
overview[["buildings_to_check", "businesses_scored"]] = overview[["buildings_to_check", "businesses_scored"]].fillna(0).astype(int)
if market_ok:
    overview = overview.merge(market[["district", "retail_vacancy_pct"]], on="district", how="left")
display(overview.round(3))

# %%
#@title Figures
FIGURES = Path("results/figures")
FIGURES.mkdir(parents=True, exist_ok=True)
INK, ACCENT, WARM, PALE = "#16313f", "#007a80", "#a9521a", "#dde4e8"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": PALE,
                     "axes.titleweight": "bold", "axes.titlecolor": INK, "font.size": 10})
percent = lambda digits: plt.FuncFormatter(lambda v, _: f"{v:.{digits}%}")


def label_bars(axis, values, fmt):
    for x, y in enumerate(values):
        axis.text(x, y, fmt.format(y), ha="center", va="bottom", color=INK, fontweight="bold")


def save(figure, name):
    figure.tight_layout()
    figure.savefig(FIGURES / name, dpi=180, bbox_inches="tight")
    plt.show()


order = overview.sort_values("buildings_to_check")
figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [3, 2]})
left.barh(order.district, order.buildings_to_check, color=ACCENT)
left.set_title("Vacancy Screen · buildings to check by district")
left.set_xlabel("Buildings where every storefront business has closed")
right.bar(["Baseline", "Permit-signal model"], screen_checks.roc_auc, color=[PALE, ACCENT])
right.set_ylim(0.5, 1)
right.set_title("Holdout · ranking quality (AUC)")
label_bars(right, screen_checks.roc_auc, "{:.2f}")
save(figure, "vacancy-screen.png")

district_risk = risk.groupby("district").closure_probability.mean().sort_values()
risk_best = risk_checks.loc[risk_checks.selected].iloc[0]
holdout_rates = [risk_best.mean_prediction, risk_best.observed_rate]
figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [3, 2]})
left.hlines(district_risk.index, 0, district_risk, color=PALE)
left.plot(district_risk, district_risk.index, "o", color=ACCENT)
left.xaxis.set_major_formatter(percent(1))
left.set_title("Closure Risk · December 2026 closure risk")
right.bar(["Predicted", "Observed"], holdout_rates, color=[ACCENT, WARM])
right.yaxis.set_major_formatter(percent(1))
right.set_title("Holdout · January–October 2026")
label_bars(right, holdout_rates, "{:.2%}")
save(figure, "closure-risk.png")

# Every district and every business type. Types that reach 30% somewhere get their own fully labeled panel;
# the long tail sits in a compact panel that labels only cells of 5% or more. One blue ramp, light to dark.
from matplotlib.colors import LinearSegmentedColormap, Normalize
LABEL = {"23": "Constr-\nuction", "31-33": "Manufac-\nturing", "42": "Whole-\nsale", "44-45": "Retail\ntrade",
         "48-49": "Trans-\nport", "51": "Infor-\nmation", "52": "Finance", "53": "Real\nestate", "54": "Profes-\nsional",
         "56": "Admin.\nsupport", "61": "Educa-\ntion", "62": "Health\ncare", "71": "Arts &\nrecreation",
         "72": "Food &\nlodging", "81": "Other\nservices"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
shade = Normalize(vmin=0, vmax=0.7)
heat = opening_mix.pivot(index="district", columns="sector", values="probability")
heat = heat[heat.mean().sort_values(ascending=False).index]                      # most common types first
leader, ranked = heat.idxmax(axis=1), np.sort(heat.to_numpy(), axis=1)
margin = pd.Series(ranked[:, -1] - ranked[:, -2], index=heat.index)
heat = heat.loc[heat.max(axis=1).sort_values(ascending=False).index]             # clearest leader first
year = panel.loc[panel.month.between(FORECAST_MONTH - pd.DateOffset(months=13), FORECAST_MONTH - pd.DateOffset(months=2))]
openings_12m = year.groupby("district").openings.sum().reindex(heat.index).astype(int)
shown = pd.concat([heat, heat.mean().to_frame("All 12 districts (average)").T])
major = [c for c in shown.columns if heat[c].max() >= 0.30]
minor = [c for c in shown.columns if c not in major]

figure = plt.figure(figsize=(13.5, 7.2))
grid = figure.add_gridspec(1, 4, width_ratios=[len(major) * 1.0, len(minor) * 0.52, 1.4, 0.1], wspace=0.03)
panels = [(figure.add_subplot(grid[0]), major, 0.0, "Types that reach 30% or more somewhere"),
          (figure.add_subplot(grid[1]), minor, 0.05, "All other types (under 5% left blank)")]
for axis, columns, floor, heading in panels:
    block = shown[columns]
    axis.imshow(block, cmap=BLUES, norm=shade, aspect="auto")
    axis.set_xticks(range(len(columns)), [f"{LABEL[c]}\n({c})" for c in columns], fontsize=8 if floor == 0 else 7)
    axis.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=2)
    axis.set_yticks(range(len(shown)), shown.index if axis is panels[0][0] else [], fontsize=9.5)
    axis.axhline(len(heat) - 0.5, color="white", linewidth=4)
    axis.set_title(heading, fontsize=9.5, color=INK, loc="left", pad=34, fontweight="bold")
    for (i, j), value in np.ndenumerate(block.to_numpy()):
        is_leader = i < len(heat) and columns[j] == leader[shown.index[i]]
        if value >= floor or is_leader:
            axis.text(j, i, f"{value:.1%}", ha="center", va="center", fontsize=9 if floor == 0 else 7,
                      fontweight="bold" if is_leader else "normal", color="white" if value > 0.40 else INK)
        if is_leader:
            axis.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, edgecolor=WARM, linewidth=2.2))
    for spine in axis.spines.values():
        spine.set_visible(False)

evidence = figure.add_subplot(grid[2])
evidence.set_xlim(0, 2); evidence.set_ylim(len(shown) - 0.5, -0.5); evidence.axis("off")
evidence.set_title("Evidence", fontsize=9.5, color=INK, loc="left", pad=34, fontweight="bold")
evidence.text(0.5, -0.65, "openings,\npast year", ha="center", va="bottom", fontsize=8, color=INK)
evidence.text(1.5, -0.65, "lead over\n2nd type", ha="center", va="bottom", fontsize=8, color=INK)
for i, district in enumerate(heat.index):
    evidence.text(0.5, i, f"{openings_12m[district]:,}", ha="center", va="center", fontsize=9, color=INK)
    evidence.text(1.5, i, f"{margin[district]:.1%}", ha="center", va="center", fontsize=9, color=INK)

scale = figure.add_subplot(grid[3])
figure.colorbar(plt.cm.ScalarMappable(norm=shade, cmap=BLUES), cax=scale,
                format=plt.FuncFormatter(lambda v, _: f"{v:.0%}")).set_label("Chance of this type", fontsize=9)
scale.tick_params(labelsize=8)
# Title and note ride on the first panel so the tight layout keeps them snug above the headings.
lead = panels[0][0]
lead.annotate("Opening Mix · December 2026 · chance the next recorded opening in each district is each business type",
              (0, 1), xycoords="axes fraction", xytext=(-150, 70), textcoords="offset points",
              fontsize=12.5, fontweight="bold", color=INK, annotation_clip=False)
lead.annotate("Orange box = the district's most likely type. Rows run from the clearest leader to the most even mix; "
              "each row adds to 100%. Audubon Park has only 3 openings, so its shares are less certain.",
              (0, 1), xycoords="axes fraction", xytext=(-150, 54), textcoords="offset points",
              fontsize=9, color=INK, annotation_clip=False)
save(figure, "opening-mix-districts.png")

college = opening_mix.query("district == 'College Park'").head(6).iloc[::-1]
figure, axis = plt.subplots(figsize=(9, 4))
axis.barh(college.industry.str.split(" \\(").str[0], college.probability, color=[PALE] * 5 + [ACCENT])
axis.xaxis.set_major_formatter(percent(0))
for y, value in enumerate(college.probability):
    axis.text(value, y, f" {value:.1%}", va="center", color=INK)
axis.set_title("Opening Mix · College Park, December 2026")
save(figure, "opening-mix-college-park.png")

# %% [markdown]
# ## 11. Checks
#
# ### Keys, dates and totals

# %%
checks = {
    "one row per receipt case": cases.index.is_unique,
    "one row per Vacancy Screen building": screen.street.is_unique,
    "one row per Opening Mix district and type": not opening_mix.duplicated(["district", "sector"]).any(),
    "no case opened or closed after the cutoff": bool(cases.opened.le(AS_OF).all() and cases.closed.dropna().le(AS_OF).all()),
    "no permit or code case after the cutoff": bool(permit_events.processed.le(AS_OF).all() and code_first.opened.le(AS_OF).all()),
    "Opening Mix probabilities total 100% in each district": bool(opening_mix.groupby("district").probability.sum().sub(1).abs().lt(1e-9).all()),
    "every district has Closure Risk and Opening Mix results": bool(overview.businesses_scored.gt(0).all() and overview.chance.notna().all()),
}
display(pd.Series(checks, name="passed").to_frame())
assert all(checks.values())

# The City can correct records dated before the cutoff. Compare today's download with the counts on December 1, 2026.
drift = pd.DataFrame({"downloaded": [len(receipts), len(permits), len(code_cases)],
                      "December 1, 2026": [40_135, 132_086, 32_049]},
                     index=["receipt license lines", "permit applications", "code cases"])
drift["change"] = drift.downloaded - drift["December 1, 2026"]
display(drift)
if drift.change.ne(0).any():
    print("The City has changed records since December 1, 2026, so results may differ slightly from the report.")

# %% [markdown]
# ### Stress tests
# Each test breaks the input on purpose and checks that the result does not change. The look-ahead tests rebuild the monthly tables from cases whose later history has been rewritten, so they catch leaks in the features as well as in the labels.

# %%
def same(a, b):
    return a.shape == b.shape and np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True)


stress = []
shuffled = receipt_cases(receipts.sample(frac=1, random_state=SEED))[1]
stress.append(("Shuffle every receipt line", shuffled.sort_index().equals(cases[shuffled.columns].sort_index())))
doubled = receipt_cases(pd.concat([receipts, receipts.sample(1000, random_state=SEED)]))[1]
stress.append(("Add 1,000 duplicate receipt lines", doubled.sort_index().equals(cases[doubled.columns].sort_index())))
bad = receipts.head(5).assign(case_number=["", None, "STRESS-1", "STRESS-2", "STRESS-3"],
                              business_open_date=["x", "x", "not a date", "2031-01-01T00:00:00.000", None])
stress.append(("Add blank IDs, bad dates and a future opening",
               not receipt_cases(pd.concat([receipts, bad]))[1].index.str.startswith("STRESS").any()))

# Rewrite history after June 2026: half the open businesses close in August and 300 new ones open.
replay_month = pd.Timestamp("2026-06-01")
still_open = cases.opened.le(replay_month) & ~cases.closed.le("2026-07-31")
rewritten = cases.copy()
rewritten.loc[still_open & (np.random.default_rng(SEED).random(len(cases)) < 0.5), "closed"] = pd.Timestamp("2026-08-15")
newcomers = cases.sample(300, random_state=SEED).assign(opened=pd.Timestamp("2026-08-01"), closed=pd.NaT)
rewritten = pd.concat([rewritten, newcomers.set_axis(newcomers.index + "-NEW")])
fit_before = replay_month - pd.offsets.MonthBegin(1)


def risk_replay(frame):
    months = build_business_months(frame, build_panel(frame), replay_month)
    labeled = months.dropna(subset=["closed_this_month"])
    rows = months.loc[months.month.eq(replay_month)].sort_values("case_number")
    return score_risk(labeled.loc[labeled.month.lt(fit_before)], rows.copy())[RISK[2]]


def opening_mix_replay(frame):
    shares = with_shares(build_panel(frame))
    fit = shares.loc[shares.month.between("2019-01-01", fit_before - pd.offsets.MonthBegin(1)) & shares.openings.notna()]
    return score_opening_mix(fit, shares.loc[shares.month.eq(replay_month)].copy())[MIX]


stress.append(("Closure Risk forecast for June 2026 ignores rewritten later history",
               same(risk_replay(cases), risk_replay(rewritten))))
stress.append(("Opening Mix forecast for June 2026 ignores rewritten later history",
               same(opening_mix_replay(cases), opening_mix_replay(rewritten))))
day = pd.Timestamp("2025-06-30")
later = storefronts.assign(closed=storefronts.closed.where(storefronts.closed.le(day), pd.Timestamp("2025-08-01")))
arrivals = storefronts.sample(200, random_state=SEED).assign(opened=day + pd.DateOffset(days=10), closed=pd.NaT)
stress.append(("Vacancy Screen snapshot ignores closures and openings after its date",
               building_snapshot(day).equals(building_snapshot(day, pd.concat([later, arrivals])))))
stress.append(("Vacancy Screen chances stay between 0 and 1", bool(screen.chance_still_empty.dropna().between(0, 1).all())))

stress = pd.DataFrame(stress, columns=["stress test", "passed"])

display(stress)
assert stress.passed.all()

# %% [markdown]
# ### How solid is each model's win?
# The holdout is one sample of what can happen. I redraw its rows with replacement 300 times and count how often the released method still beats its baseline. A share near 100% is a reliable win; a lower share means the gain is real on average but could be luck.

# %%
# Does each released model's win over its baseline survive resampling? Draw the holdout rows with
# replacement 300 times and count how often the chosen method still has the lower log loss.
binary_loss = lambda label: lambda rows, m: log_loss(rows[label], rows[m], labels=[0, 1])
weighted_loss = lambda rows, m: float(np.average(-np.log(rows[m]), weights=rows.openings))
robustness = []
for model, holdout, checks_table, loss in [
        ("Closure Risk", risk_holdout, risk_checks, binary_loss("closed_this_month")),
        ("Opening Mix", mix_holdout, mix_checks, weighted_loss),
        ("Vacancy Screen", screen_holdout, screen_checks, binary_loss("still_empty"))]:
    chosen, baseline = checks_table.method[checks_table.selected].iloc[0], checks_table.method.iloc[0]
    draws = np.random.default_rng(SEED).integers(0, len(holdout), size=(300, len(holdout)))
    gaps = np.array([loss(holdout.iloc[d], chosen) - loss(holdout.iloc[d], baseline) for d in draws])
    robustness.append({"model": model, "chosen": chosen, "baseline": baseline,
                       "share_of_resamples_won": (gaps < 0).mean(),
                       "log_loss_gain_low": -np.percentile(gaps, 97.5), "log_loss_gain_high": -np.percentile(gaps, 2.5)})
robustness = pd.DataFrame(robustness)
display(robustness.round(4))
for row in robustness.itertuples():
    verdict = "a reliable win" if row.share_of_resamples_won >= 0.95 else "a likely but uncertain win"
    print(f"{row.model}: \"{row.chosen}\" beats \"{row.baseline}\" in {row.share_of_resamples_won:.0%} of resamples, {verdict}.")

# %% [markdown]
# ### Are the latest closures still being recorded?
# November 2026 is left out because its closures are still arriving. Is October complete? I compare each 2026 month's closure rate with the same month's average in 2023–2025, then rerun Closure Risk treating October as incomplete. The rule (only November is left out) was set before this check, so the check is reported rather than used to change the rule.

# %%
labeled = business_months.dropna(subset=["closed_this_month"])
monthly_rate = labeled.groupby("month").closed_this_month.mean()
seasonal = monthly_rate[monthly_rate.index.year.isin([2023, 2024, 2025])].groupby(lambda m: m.month).mean()
recent = monthly_rate[monthly_rate.index.year == 2026]
lag_check = pd.DataFrame({"closure_rate": recent, "same_month_2023_2025": recent.index.month.map(seasonal)})
lag_check["ratio"] = lag_check.closure_rate / lag_check.same_month_2023_2025
display(lag_check.round(4))
without_october = run_risk(business_months.loc[business_months.month.ne("2026-10-01")], FORECAST_MONTH)[1]
sensitivity = pd.concat([risk_checks.assign(holdout="January–October 2026"),
                         without_october.assign(holdout="January–September 2026")])
sensitivity = sensitivity.loc[sensitivity.selected, ["holdout", "method", "log_loss", "roc_auc", "observed_to_predicted", "released"]]
display(sensitivity.round(4))
print("If October is still incomplete, the 2026 closure rate was higher than measured and the model underpredicts it "
      f"by a ratio of {sensitivity.observed_to_predicted.iloc[1]:.2f}. Its ranking still beats the baseline, but its "
      "absolute probabilities should be read as a lower bound.")

# %% [markdown]
# ## 12. Export
# The three outputs, the model checks and the figures go into one results ZIP.

# %%
RESULTS = Path("results")
tables = {"vacancy-screen.csv": screen, "closure-risk.csv": risk,
          "opening-mix.csv": opening_mix, "district-overview.csv": overview,
          "vacancy-screen-checks.csv": screen_checks, "closure-risk-checks.csv": risk_checks,
          "opening-mix-checks.csv": mix_checks, "continuity-checks.csv": continuity_checks,
          "receipt-cleaning-audit.csv": audit.rename("count").to_frame(), "district-match-rates.csv": match_rates,
          "market-report-context.csv": market, "market-report-grade.csv": market_grade.to_frame(),
          "stress-tests.csv": stress, "model-robustness.csv": robustness, "closure-lag-check.csv": lag_check,
          "closure-risk-sensitivity.csv": sensitivity, "api-drift.csv": drift}
for name, table in tables.items():
    labeled_rows = table.index.name is not None or not pd.api.types.is_integer_dtype(table.index)
    table.to_csv(RESULTS / name, index=labeled_rows)
with zipfile.ZipFile("Orlando_Vacancy_Results.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
    for path in sorted(RESULTS.rglob("*.*")):
        bundle.write(path, path.relative_to(RESULTS))
print(f"Saved {len(tables)} tables and {len(list(FIGURES.glob('*.png')))} figures to Orlando_Vacancy_Results.zip")

# %% [markdown]
# ## 13. Limitations
# - Receipts record paperwork, not the street. The dataset does not say when a closure was entered, so a replay treats a late-filed closure as known on its date, and the Vacancy Screen flags buildings for a visit rather than declaring them vacant.
# - The receipts' `received_date` is reset at each renewal and their last-issue date stopped updating around 2022, so neither is used. Some businesses that stopped operating without a recorded closure therefore still count as open.
# - Suite numbers on receipts are inconsistent, so the Vacancy Screen works at the building level and misses a single empty suite in a building with other tenants still open.
# - About 27% of receipt cases have no single industry and are left out of the Opening Mix. Cases that do not match a commercial or office building (hospitals and residential towers, for example) are left out of Closure Risk and the Vacancy Screen.
# - Closures jumped in early 2026, and October 2026 may still be incomplete. Treating October as incomplete pushes Closure Risk past the calibration limit (section 11), so its probabilities are best read as a lower bound and its ranking as the main result.
# - The market report describes 2023 and is context only; it does not enter any model.
