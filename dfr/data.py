"""Data loading, harmonisation and splitting for the BRFSS 2015 / 2021 cohorts."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BINARY = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
          "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
          "NoDocbcCost", "DiffWalk"]
NUMERIC = ["BMI", "MentHlth", "PhysHlth"]
ORDINAL = ["GenHlth", "Education", "Income"]
DEMOGRAPHIC = ["Sex", "Age"]
FEATURES = BINARY + NUMERIC + ORDINAL + DEMOGRAPHIC
PERTURBABLE = BINARY + NUMERIC + ORDINAL          # demographics are never perturbed
BOUNDS = {"BMI": (12, 98), "MentHlth": (0, 30), "PhysHlth": (0, 30),
          "GenHlth": (1, 5), "Education": (1, 6), "Income": (1, 8)}

AGE_GROUPS = ["18-34", "35-49", "50-64", "65+"]
SEX_GROUPS = ["Female", "Male"]


def _finish(df: pd.DataFrame, label_col: str, dedup: bool) -> pd.DataFrame:
    """Binary target (prediabetes or diabetes = 1), group labels, optional exact de-duplication."""
    out = df[FEATURES].astype(float).copy()
    out["y"] = (df[label_col] > 0).astype(int).values
    if dedup:
        out = out.drop_duplicates(subset=FEATURES + ["y"]).reset_index(drop=True)
    out["age_group"] = pd.cut(out["Age"], [0, 3, 6, 9, 13], labels=AGE_GROUPS).astype(str)
    out["sex_group"] = np.where(out["Sex"] == 1, "Male", "Female")
    return out


def load_2015(path: str, dedup: bool = True) -> pd.DataFrame:
    return _finish(pd.read_csv(path), "Diabetes_012", dedup)


def load_2021(path: str, dedup: bool = True) -> pd.DataFrame:
    """BRFSS 2021 extract. INCOME3 (11 levels) is collapsed to the INCOME2 coding used in 2015:
    levels 1-7 are identical; 8-11 (>= $75k in finer bands) map to 8 (>= $75k)."""
    raw = pd.read_csv(path)
    raw["Income"] = raw["Income"].clip(upper=8)
    return _finish(raw, "Diabetes", dedup)


def split(df: pd.DataFrame, seed: int, val: float = 0.2, test: float = 0.2):
    """Stratified train / validation / test split (60/20/20 by default)."""
    trval, te = train_test_split(df, test_size=test, stratify=df["y"], random_state=seed)
    tr, va = train_test_split(trval, test_size=val / (1 - test), stratify=trval["y"],
                              random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)
