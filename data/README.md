# Input data

| File | Rows | Source | Licence |
| --- | --- | --- | --- |
| `brfss2015.csv` | 253,680 | CDC Diabetes Health Indicators (`diabetes_012_health_indicators_BRFSS2015.csv`), UCI Machine Learning Repository, [doi:10.24432/C53919](https://doi.org/10.24432/C53919) | CC BY 4.0 |
| `brfss2021.csv` | 236,378 | Built from the CDC BRFSS 2021 public-use file (LLCP2021) with the same 21-variable construction as the 2015 release | U.S. government public domain (CDC BRFSS) |

`SHA256SUMS` holds the checksums of both files; `reproduce.sh` verifies them before running.

## Outcome and features

The outcome is `Diabetes_012` (2015) / `Diabetes` (2021): 0 = no diabetes or diabetes only during
pregnancy, 1 = prediabetes, 2 = diabetes. The pipeline models 1 or 2 as the positive class.
Features: 13 binary indicators, BMI, poor mental and physical health days, general health,
education, income, sex and age (13 five-year bands).

## 2021 construction and harmonisation

The 2021 file was produced by the openly available notebook
`Data_Wrangling_CDC_BRFSS_Survey_2021.ipynb`
(GitHub: `Prasun157/BRFSS-2021-Diabetes-Insight-A-Data-Science-Approach`). It applies the
2015 variable definitions to the CDC LLCP2021 file: DIABETE4 is recoded as for 2015, the
"don't know / refused" codes (7, 9, 77, 99) are dropped, and 88 is recoded to 0 for the day counts.
INCOME3 has 11 bands in 2021 rather than 8; `dfr/data.py` collapses bands 8 to 11 (all
≥ $75,000) into band 8 to match 2015.

## De-duplication

`dfr.data.load_2015` and `load_2021` remove exact duplicate rows (all features plus the outcome)
before any split. This gives 229,712 rows for 2015 and 214,860 for 2021. Without this step,
identical respondents fall on both sides of a random split and inflate AUC by about 0.017
(Section 4.7 of the paper).
