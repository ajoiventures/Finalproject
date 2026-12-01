# Technical review guide · Orlando Main Street Vacancy

Use the [Colab notebook](https://colab.research.google.com/github/ajoiventures/Finalproject/blob/main/notebooks/Orlando_Vacancy_MVP.ipynb) to reproduce the complete November 30, 2026 run from the City's live APIs. The same code is readable as plain Python in [src/orlando_pipeline.py](src/orlando_pipeline.py), and every check table is in [validation/](validation/).

| Tool | Where to look in the notebook | What to check |
|---|---|---|
| Vacancy Screen | Section 8: `building_snapshot`, `still_empty`, `score_screen` | Candidates use only businesses opened and closures dated by each replay date; replays stop 18 months before the cutoff; fits end six months before the first scored replay |
| Closure Risk | Sections 4 and 6: `build_business_months`, `building_activity`, `score_risk` | Every feature is lagged two months; November 2026 is left out; models are shifted to the latest 12 months; baselines get the same recent rate |
| Opening Mix | Sections 4 and 7: `build_panel`, `score_opening_mix` | Probabilities total 100% per district and month; the holdout refit matches the released forecast |
| All | Section 5: `contest`; Section 11: stress tests and resampling | One shared rule chooses on validation and gates on the holdout |

## Review request

> Audit this project for an urban data structures course. Trace one row through each tool. For each concern, cite the function, the output and a reproducible check. Prioritize join grain, date leakage, denominators, and claims that go beyond what the outcome labels support.

## Known-answer checks

- Today's downloads match the December 1, 2026 counts: 40,135 receipt lines, 132,086 permits and 32,049 code cases. [API drift](validation/api-drift.csv)
- 36,462 receipt cases remain after cleaning. [Cleaning audit](validation/receipt-cleaning-audit.csv)
- The 12 districts sum to 146 Vacancy Screen buildings and 3,415 Closure Risk businesses. [District overview](validation/district-overview.csv)
- Closure Risk predicted 1.47% against 1.81% observed on January–October 2026, with log loss 0.0878 against 0.0910. [Closure Risk checks](validation/closure-risk-checks.csv)
- Opening Mix probabilities sum to one in each district; holdout log loss is 1.061 against 1.610 on 603 openings. [Opening Mix checks](validation/opening-mix-checks.csv)
- Closure Risk was rerun with October 2026 treated as incomplete: calibration ratio 1.27, ranking AUC 0.65. [Sensitivity](validation/closure-risk-sensitivity.csv)
- The Vacancy Screen's permit-signal model beats months-empty history in 89% of 300 resamples. [Resampling](validation/model-robustness.csv)

## Design decisions a reviewer should know

- The receipts' `received_date` is reset at each renewal (more than 9,000 cases on July 1–2, 2023), so it is not used to decide when a business became known.
- Closure Risk exports a row number, not the receipt case number, because case numbers link to owner names and phone numbers in the public dataset.
- The dataset has no field for when a closure was entered, so a replay treats a late-filed closure as known on its date. This is stated as a limitation.
