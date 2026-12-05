"""Model factory, equal-budget tuning, and the two non-learned baselines."""
import numpy as np
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .data import BINARY, DEMOGRAPHIC, NUMERIC, ORDINAL, FEATURES

LEARNED = ["Logistic Regression", "Random Forest", "Linear SVM", "XGBoost"]


def preprocessor() -> ColumnTransformer:
    scaled = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer([
        ("num", scaled, NUMERIC + ORDINAL),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY),
        ("demo", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                           ("scale", StandardScaler())]), DEMOGRAPHIC)])


def base_estimator(name: str, spw: float, seed: int):
    """Class weighting as in the original study design (balanced weights / scale_pos_weight)."""
    if name == "Logistic Regression":
        return LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    if name == "Random Forest":
        return RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed)
    if name == "Linear SVM":
        return CalibratedClassifierCV(LinearSVC(class_weight="balanced", dual=False,
                                                random_state=seed), method="sigmoid", cv=3)
    if name == "XGBoost":
        return xgb.XGBClassifier(scale_pos_weight=spw, eval_metric="logloss", n_jobs=-1,
                                 tree_method="hist", random_state=seed)
    raise ValueError(name)


SEARCH = {
    "Logistic Regression": {"clf__C": np.logspace(-3, 2, 20)},
    "Random Forest": {"clf__n_estimators": [100, 200], "clf__max_depth": [8, 12, 16, None],
                      "clf__min_samples_leaf": [1, 5, 20, 50],
                      "clf__max_features": ["sqrt", 0.33, 0.5]},
    "Linear SVM": {"clf__estimator__C": np.logspace(-3, 1, 20)},
    "XGBoost": {"clf__n_estimators": [100, 200, 400], "clf__max_depth": [3, 4, 5, 6, 8],
                "clf__learning_rate": [0.03, 0.05, 0.1, 0.2], "clf__subsample": [0.7, 0.85, 1.0],
                "clf__colsample_bytree": [0.6, 0.8, 1.0], "clf__min_child_weight": [1, 5, 20]},
}
N_ITER = 12          # identical search budget for every learned model


def make_pipeline(name, spw, seed, params=None):
    pipe = Pipeline([("pre", preprocessor()), ("clf", base_estimator(name, spw, seed))])
    if params:
        pipe.set_params(**params)
    return pipe


def tune(name, X, y, seed=0):
    """Equal-budget randomised search (12 configs x 3-fold CV, ROC-AUC), preprocessing inside folds."""
    spw = (y == 0).sum() / (y == 1).sum()
    search = RandomizedSearchCV(make_pipeline(name, spw, seed), SEARCH[name], n_iter=N_ITER,
                                scoring="roc_auc", cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                                random_state=seed, n_jobs=1, refit=False)
    search.fit(X[FEATURES], y)
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}, \
        float(search.best_score_)


class ADAAdaptedScore(BaseEstimator, ClassifierMixin):
    """American Diabetes Association risk test, adapted to the 5 of 7 items available in BRFSS
    (age, sex, hypertension, physical inactivity, BMI; family history and gestational diabetes
    are not collected). Integer score 0-9; predict_proba returns score/9 for ranking only."""
    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1]); return self

    @staticmethod
    def points(X):
        age = np.select([X["Age"] <= 4, X["Age"] <= 6, X["Age"] <= 8], [0, 1, 2], 3)
        bmi = np.select([X["BMI"] < 25, X["BMI"] < 30, X["BMI"] < 40], [0, 1, 2], 3)
        return age + (X["Sex"] == 1) + (X["HighBP"] == 1) + (X["PhysActivity"] == 0) + bmi

    def predict_proba(self, X):
        s = np.asarray(self.points(X), float) / 9.0
        return np.c_[1 - s, s]


def demographics_only(seed):
    """Age + sex logistic regression: what is predictable from demographics alone."""
    return Pipeline([("pre", ColumnTransformer([("d", StandardScaler(), DEMOGRAPHIC)])),
                     ("clf", LogisticRegression(class_weight="balanced", random_state=seed))])
