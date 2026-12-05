# Legacy code (not maintained)

This folder preserves the original course-project implementation (`src/`, `main.py`, the
Streamlit dashboard, notebooks and tests) exactly as first uploaded. It is **not** the code
behind the published results and is kept only for reference.

The paper's analysis lives in `dfr/` at the repository root. That code corrects several
issues in this version:
- exact duplicate rows are removed before splitting;
- operating points are chosen on a validation split rather than using the default 0.5;
- every model gets the same tuning budget;
- the pipeline is replicated over ten seeds with multiplicity-controlled tests;
- degradation is resolved by subgroup;
- temporal validation uses real BRFSS 2021 data.

Its data paths point to folders that no longer exist, so it will not run unchanged.
