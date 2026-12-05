# Integrated audit framework for ML-based diabetes screening

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24854732.svg)](https://doi.org/10.5281/zenodo.24854732)
[![tests](https://github.com/abiya005/Diabetes/actions/workflows/tests.yml/badge.svg)](https://github.com/abiya005/Diabetes/actions/workflows/tests.yml)

Code, data and results for the paper:

> N. R. Thaleeparambil, Gayathri M P, A. Biju, D. Yogish.
> *An integrated audit framework using operating-point, subgroup, robustness and temporal analyses for equitable machine learning-based diabetes screening.*
> Manuscript under review, 2026. Code archive: [10.5281/zenodo.24854732](https://doi.org/10.5281/zenodo.24854732)

The study evaluates logistic regression, random forest, a Platt-calibrated linear SVM and XGBoost,
together with an adapted ADA risk score and an age+sex model, on 229,712 de-duplicated BRFSS 2015
respondents, with temporal validation on 214,860 BRFSS 2021 respondents. Every model is evaluated
over ten seeds on discrimination, calibration, age and sex subgroup error, robustness to missing
and corrupted answers, temporal transportability, and age-specific threshold mitigation.

## Reproduce the paper in one command

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.13
pip install -r requirements.txt
bash reproduce.sh
```

About 20 minutes on a 2-core CPU. The script checks the input checksums, then reruns tuning,
training on ten seeds, inference and the duplicate-retention analysis. It then regenerates every
table and figure in `reproduction/paper_outputs/` and finishes with `scripts/verify.py`, which
compares all 400+ values quoted in the manuscript against `paper_outputs/numbers.json`:

```
Checked 4xx reported values; skipped 12 hardware-dependent timings/sizes.
All reported values reproduced exactly.
```

Training times, inference latency and model sizes (Table 10) depend on hardware and are
reported but not enforced.

## Run the tests

```bash
pytest          # 23 tests, about 20 seconds
```

The tests cover the metric and statistics code (including DeLong against scikit-learn and Holm
against textbook values), the three perturbation mechanisms, the cohort counts reported in the
paper, and an end-to-end smoke run of every stage, table and figure.

## Repository layout

```
dfr/                 the analysis package (one implementation of every metric)
  data.py            loading, 2021 income harmonisation, exact de-duplication, 60/20/20 split
  models.py          model factory, equal-budget tuning, ADA-adapted score, Age+Sex baseline
  evaluation.py      thresholds, metrics, group gaps, bootstrap, DeLong, permutation, Holm
  perturb.py         MCAR, self-masking MNAR and corruption (age and sex never perturbed)
  run.py             staged runner: tune | seed N... | extras | collect | all
  tables.py          LaTeX tables + numbers.tex (every number quoted in the paper)
  figures.py         publication figures
data/                input data, provenance notes and SHA-256 checksums
results/             the per-seed results reported in the paper
paper_outputs/       tables, figures and numbers.tex/json generated from results/
scripts/verify.py    compares a reproduction run against paper_outputs/
reproduce.sh         end-to-end reproduction
tests/               pytest suite
legacy/              the original course-project code, kept for reference (not maintained)
```

Every stage can also be run on its own and safely re-run:

```bash
python -m dfr.run data/brfss2015.csv data/brfss2021.csv results tune
python -m dfr.run data/brfss2015.csv data/brfss2021.csv results seed 0 1 2
python -m dfr.run data/brfss2015.csv data/brfss2021.csv results extras 1000 1000
python -m dfr.run data/brfss2015.csv data/brfss2021.csv results collect
python -m dfr.tables  results paper_outputs
python -m dfr.figures results paper_outputs
```

## Data

See [`data/README.md`](data/README.md) for provenance, licences and the variable construction.
Both files are public, de-identified survey extracts; the 2015 file contains 23,968 exact
duplicate rows, which the pipeline removes before splitting.

## Citation

If you use this code, please cite the paper and the archived code (see `CITATION.cff`).

## Licence

Code: MIT (see `LICENSE`). Data: see `data/README.md`.
