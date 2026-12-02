# Orlando Main Street Vacancy · URP6295

## Submission files

- [Open the GitHub notebook in Colab](https://colab.research.google.com/github/ajoiventures/Finalproject/blob/main/notebooks/Orlando_Vacancy_MVP.ipynb) · [Executed notebook](notebooks/Orlando_Vacancy_MVP.ipynb)
- [Final report PDF](report/Orlando_Main_Street_Vacancy_Report.pdf) and [editable report](report/Orlando_Main_Street_Vacancy_Report.docx)
- [Slide PDF](presentation/Orlando_Main_Street_Vacancy_URP6295.pdf) and [editable slides with speaker notes](presentation/Orlando_Main_Street_Vacancy_URP6295.pptx)
- [Practice Colab](https://colab.research.google.com/github/ajoiventures/Finalproject/blob/main/notebooks/Orlando_Vacancy_Teaching.ipynb) and the [local practice notebook](notebooks/Orlando_Vacancy_Teaching.ipynb)
- [Results ZIP](outputs/Orlando_Vacancy_Results.zip) · [Notebook source](src/orlando_pipeline.py) · [Technical review guide](AI_REVIEW.md)

## Urban question

How can Orlando Main Street managers use public records to decide which storefronts to check, which businesses to follow up with, and which business types to recruit?

## Data

Every source is downloaded live from a City of Orlando API and limited to records dated on or before **November 30, 2026**. Nothing is stored in the notebook.

| Source | API | Used as |
|---|---|---|
| Business tax receipts | Socrata `7388-4re5` | 40,135 license lines become 36,462 receipt cases with opening and closing dates |
| Permit applications | Socrata `ryhf-m453` | 132,086 applications: monthly district counts and recent permits at each building |
| Code enforcement cases | Socrata `k6e8-nw6w` | 32,049 cases: monthly district counts |
| Main Street boundaries | ArcGIS `OrlandoMainStreetProgram` | The 12 districts |
| Existing land use | ArcGIS `OrlandoExistingLandUse` | 3,879 commercial and office points on 2,689 building addresses |
| Zoning | ArcGIS `OrlandoLUZoning` | Each building's zone |
| 2024 Market Report | City PDF | 2023 retail vacancy and resident spending, parsed live and graded before use |

## Three tools

| Tool | Question | One row | Output |
|---|---|---|---|
| **Vacancy Screen** | Which storefronts should I check? | A building where every storefront business on record has closed | [vacancy-screen.csv](outputs/vacancy-screen.csv) · 146 rows |
| **Closure Risk** | Which businesses could report a closure next month? | An open storefront business | [closure-risk.csv](outputs/closure-risk.csv) · 3,415 rows |
| **Opening Mix** | What kind of business is likely to open next? | A district and business type | [opening-mix.csv](outputs/opening-mix.csv) · 180 rows |

## Input and output

| | Data structure | Description | File | Example |
|---|---|---|---|---|
| **Input** | Tabular | One row is a business tax receipt license line: district, license type, address, opening and closing date. 40,135 lines for the 12 districts, downloaded live; the small example has the 9 lines at 1315 Edgewater Drive | [data/input_example.csv](data/input_example.csv) | [input_example.png](input_example.png) |
| **Output 1** | Tabular | Vacancy Screen: one row is a building where every storefront business has closed, with its chance of no new opening. 146 rows | [outputs/vacancy-screen.csv](outputs/vacancy-screen.csv) | [output_example.png](output_example.png) |
| **Output 2** | Tabular | Closure Risk: one row is an open storefront business with its December 2026 closure chance. 3,415 rows | [outputs/closure-risk.csv](outputs/closure-risk.csv) | [output_example.png](output_example.png) |
| **Output 3** | Tabular | Opening Mix: one row is a district and business type with the chance the next opening is that type. 180 rows | [outputs/opening-mix.csv](outputs/opening-mix.csv) | [output_example.png](output_example.png) |

## Data loading code

Notebook: [notebooks/Orlando_Vacancy_MVP.ipynb](notebooks/Orlando_Vacancy_MVP.ipynb) (section *1. Load each source*). `socrata()` and `arcgis()` page through the City APIs and return pandas tables:

```python
receipts   = socrata("7388-4re5", RECEIPT_COLUMNS, f"main_street_district_name in {IN_DISTRICTS}")
permits    = socrata("ryhf-m453", PERMIT_COLUMNS, f"mainstreet_district in {IN_DISTRICTS} and processed_date <= '{CUTOFF}'")
code_cases = socrata("k6e8-nw6w", CODE_COLUMNS, f"mainst_descript in {IN_DISTRICTS} and casedt <= '{CUTOFF}'")
boundaries = arcgis("OrlandoMainStreetProgram", fields="BUISNESSNE")
land_use   = arcgis("OrlandoExistingLandUse", "SubTypeCode in (3, 4)", "IssuedAddress,DomainCodeTX")
zoning     = arcgis("OrlandoLUZoning", fields="Zoning", bbox=boundaries.total_bounds)
```

The small example input loads with `pd.read_csv("data/input_example.csv")`.

## Plan

1. **Fetch:** download each source and check its row count.
2. **Clean:** drop duplicate license lines, collapse them into one row per business, and hide anything after November 30, 2026.
3. **Classify:** map each license type to a NAICS industry with a dictionary.
4. **Link:** standardize addresses and join each business to one building; the join is checked to never add rows.
5. **Reshape:** build the district × industry × month panel and the business × month table, lagging every feature two months.
6. **Model:** train each tool on earlier years, pick a method on a validation year, and release it only if it beats a simple baseline on a later holdout.
7. **Check:** unique keys and row counts after every join, no record after the cutoff, every district's Opening Mix adds to 100%, seven stress tests, and an API drift check.

## Results across all 12 Main Streets

The chance applies to the next recorded opening with a known business type. [District overview CSV](validation/district-overview.csv)

| Main Street district | Buildings to check | Businesses scored | Leading next opening | Chance |
|---|---:|---:|---|---:|
| Audubon Park Garden District | 5 | 32 | Retail trade | 30.3% |
| City District | 15 | 852 | Professional services | 57.3% |
| College Park | 9 | 195 | Other services | 23.7% |
| Curry Ford West | 8 | 91 | Other services | 42.8% |
| Gateway District | 15 | 300 | Other services | 23.5% |
| Ivanhoe Village | 13 | 273 | Health care and social assistance | 59.6% |
| Mills 50 District | 24 | 367 | Health care and social assistance | 29.4% |
| Parramore District | 5 | 145 | Health care and social assistance | 15.8% |
| SoDo District | 18 | 423 | Health care and social assistance | 70.8% |
| The Milk District | 16 | 213 | Other services | 18.6% |
| Thornton Park District | 5 | 263 | Professional services | 62.7% |
| West Lakes District | 13 | 261 | Food services and lodging | 21.2% |

In College Park other services leads at 23.7%, ahead of professional services at 21.3%.

## Figures

- [Vacancy Screen](figures/vacancy-screen.png): buildings to check by district, and the model's ranking quality on the holdout.
- [Closure Risk](figures/closure-risk.png): December risk by district, and predicted against observed closures on the holdout.
- [Opening Mix across 12 districts](figures/opening-mix-districts.png) and the [College Park example](figures/opening-mix-college-park.png).

## How the results were checked

Each tool is trained on earlier data, chooses its method on a validation year, and is tested on a later holdout against a simple baseline. A method is released only if it beats the baseline's log loss on the holdout and its average prediction is within 0.8–1.25 times the observed rate.

| Tool | Released method | Holdout log loss vs baseline | Resamples won |
|---|---|---|---:|
| Closure Risk | Blended logistic and boosted model | 0.0878 vs 0.0910 | 100% |
| Opening Mix | Boosted supply and demand | 1.061 vs 1.610 | 100% |
| Vacancy Screen | Permit-signal model | 0.240 vs 0.252 | 89% |

The Vacancy Screen's gain is likely but not certain, because its holdout has about 440 buildings. A model of whether new businesses last a year did not beat the training average and is held back. Seven [stress tests](validation/stress-tests.csv) pass, including one that rewrites the history after June 2026 and confirms the June forecasts do not change. · Closure Risk was also checked with October 2026 treated as incomplete: its ranking still beats the baseline, but its calibration ratio rises to 1.27, so its probabilities are best read as a lower bound. [Sensitivity](validation/closure-risk-sensitivity.csv) · [Model checks](validation/) · [Resampling](validation/model-robustness.csv)

## How to run it

Open the [Colab notebook](https://colab.research.google.com/github/ajoiventures/Finalproject/blob/main/notebooks/Orlando_Vacancy_MVP.ipynb) and choose **Runtime → Run all**. A fresh run takes about two minutes. The first cell installs scikit-learn 1.6.1, because the boosted models give slightly different probabilities in other releases. The last cell saves the results ZIP. A drift check warns if the City has changed records since December 1, 2026.

## Limitation

Receipts record paperwork, not the street. A closure can be filed late, and some businesses that stopped operating were never closed in the records. Suite numbers are inconsistent, so the Vacancy Screen works at the building level. A dated field survey of high- and low-score buildings is the next step.

## References

- City of Orlando. (2026). *Business Tax Receipts*, *Permit Applications* and *Code Enforcement Cases*. [Receipts](https://data.cityoforlando.net/Permitting/Business-Tax-Receipts/7388-4re5) · [Permits](https://data.cityoforlando.net/Permitting/Permit-Applications/ryhf-m453) · [Code cases](https://data.cityoforlando.net/Economic-Development/Code-Enforcement-Cases/k6e8-nw6w)
- City of Orlando. *Main Street Program*, *Existing Land Use* and *Zoning* feature services. [ArcGIS services](https://services5.arcgis.com/mMuoPCaIYD4wEgDl/ArcGIS/rest/services)
- City of Orlando. (2024). *Orlando Market Report*. [Report](https://www.orlando.gov/files/sharedassets/public/v/1/departments/edv/business-development/city-of-orlando-market-report_final_november-2024.pdf)
- U.S. Census Bureau. (2022). *North American Industry Classification System*. [NAICS](https://www.census.gov/naics/)
