#!/usr/bin/env python
"""
Optimized Model Pipeline for News Bias Word Detection.

Architectural Improvements over Spinde et al. (2021):
1. Domain-Informed Contextual Feature Interactions (8 newly engineered interaction features).
2. Advanced Regularized Extreme Gradient Boosting (XGBoost with L1/L2 penalties & subsampling).
3. Configurable decision threshold, with a grid search on a validation split (tune_threshold_on_val).
"""

import os
import sys
from typing import List, Union, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, f1_score
import xgboost as xgb
import joblib

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.features import extract_features

THRESHOLD_GRID = np.linspace(0.35, 0.70, 71)


def engineer_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer 8 high-leverage linguistic and contextual interaction features:
    1. feat_net_sentiment: Net directional valence (negative - positive).
    2. feat_subjectivity_total: Weighted subjectivity (2*strong + weak).
    3. feat_emotional_charge: Emotional amplification ((neg + hyper + attitude) * strong_subj).
    4. feat_lexical_bias_total: Aggregated seed bias lexicon presence (word + context).
    5. feat_prominence: Word salience (GloVe embedding magnitude * article TF-IDF).
    6. feat_booster_ratio: Ratio of certainty boosters to hedges ((boosters+1)/(hedges+1)).
    7. feat_context_contrast: Contrast between word sentiment and context neighborhood.
    8. feat_assertion_power: Rhetorical force ((assertive_verbs + kill_verbs) * (boosters + 1)).
    """
    df = df.copy()

    def column(name):
        return df[name].fillna(0) if name in df.columns else 0

    neg = column("negative_conc")
    pos = column("positive_conc")
    strong_subj = column("strong_subj")
    weak_subj = column("weak_subj")
    tfidf = column("tfidf_art")
    glove = column("glove_vec300_norm")
    boosters = column("boosters")
    hedges = column("hedges")
    attitude = column("attitude_markers")
    hyper = column("hyperbolic_terms")
    bias_lex = column("bias_lexicon")
    bias_lex_ctx = column("bias_lexicon_context")
    neg_ctx = column("negative_conc_context")
    kill_verbs = column("kill_verbs")
    assertive = column("assertive_verbs")

    df["feat_net_sentiment"] = neg - pos
    df["feat_subjectivity_total"] = (strong_subj * 2.0) + weak_subj
    df["feat_emotional_charge"] = (neg + hyper + attitude) * strong_subj
    df["feat_lexical_bias_total"] = bias_lex + bias_lex_ctx
    df["feat_prominence"] = glove * tfidf
    df["feat_booster_ratio"] = (boosters + 1.0) / (hedges + 1.0)
    df["feat_context_contrast"] = neg - neg_ctx
    df["feat_assertion_power"] = (assertive + kill_verbs) * (boosters + 1.0)

    return df


class OptimizedNewsBiasClassifier(BaseEstimator, ClassifierMixin):
    """
    Optimized News Bias Token Classifier.
    
    Combines:
    - Interaction feature engineering
    - Fine-tuned, regularized XGBoost with tree-depth control and L1/L2 penalties
    - A decision threshold that is set directly or tuned on a validation split
    """

    def __init__(
        self,
        n_estimators: int = 450,
        max_depth: int = 6,
        learning_rate: float = 0.035,
        subsample: float = 0.85,
        colsample_bytree: float = 0.80,
        min_child_weight: int = 3,
        gamma: float = 0.15,
        reg_alpha: float = 0.2,
        reg_lambda: float = 1.2,
        threshold: float = 0.55,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.gamma = gamma
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.threshold = threshold
        self.random_state = random_state

        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_names_: List[str] = []
        self.is_fitted_ = False

    def _extract_feature_matrix(self, df: pd.DataFrame, is_train: bool = False) -> np.ndarray:
        """Extract numeric features after applying interaction feature engineering."""
        df_feat = engineer_interaction_features(df)
        if is_train:
            X, self.feature_names_ = extract_features(df_feat)
            return X

        # Features the input does not have count as 0
        return df_feat.reindex(columns=self.feature_names_).fillna(0.0).values

    def fit(self, X: pd.DataFrame, y: Union[pd.Series, np.ndarray]):
        """Fit the optimized classifier."""
        X_mat = self._extract_feature_matrix(X, is_train=True)
        y_vec = y.values if isinstance(y, pd.Series) else np.asarray(y)

        self.model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight,
            gamma=self.gamma,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            eval_metric="logloss",
            random_state=self.random_state,
            tree_method="hist",
        )

        self.model.fit(X_mat, y_vec)
        self.is_fitted_ = True
        return self

    def tune_threshold_on_val(self, X_val: pd.DataFrame, y_val: Union[pd.Series, np.ndarray], metric: str = "accuracy") -> float:
        """
        Grid search on validation split to select optimal threshold tau.
        Maximizes accuracy (or F1) on unseen validation data.
        """
        val_probs = self.predict_proba(X_val)[:, 1]
        if metric == "accuracy":
            scores = [accuracy_score(y_val, val_probs >= t) for t in THRESHOLD_GRID]
        else:
            scores = [f1_score(y_val, val_probs >= t, zero_division=0) for t in THRESHOLD_GRID]

        self.threshold = float(THRESHOLD_GRID[np.argmax(scores)])
        return self.threshold

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict posterior probability distribution [P(0), P(1)]."""
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before predict_proba.")
        X_mat = self._extract_feature_matrix(X, is_train=False)
        return self.model.predict_proba(X_mat)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict binary classification using the decision threshold."""
        probs = self.predict_proba(X)[:, 1]
        return (probs >= self.threshold).astype(int)

    def get_feature_importances(self) -> pd.DataFrame:
        """Retrieve feature importances sorted descending."""
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted to get importances.")
        importances = self.model.feature_importances_
        df_imp = pd.DataFrame({
            "feature": self.feature_names_,
            "importance": importances,
        }).sort_values(by="importance", ascending=False).reset_index(drop=True)
        return df_imp

    def save(self, filepath: str):
        """Serialize model artifact to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        bundle = {
            "model": self.model,
            "threshold": self.threshold,
            "feature_names": self.feature_names_,
            "params": {
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "learning_rate": self.learning_rate,
                "subsample": self.subsample,
                "colsample_bytree": self.colsample_bytree,
                "min_child_weight": self.min_child_weight,
                "gamma": self.gamma,
                "reg_alpha": self.reg_alpha,
                "reg_lambda": self.reg_lambda,
                "random_state": self.random_state,
            }
        }
        joblib.dump(bundle, filepath)

    @classmethod
    def load(cls, filepath: str) -> "OptimizedNewsBiasClassifier":
        """Load serialized model artifact from disk."""
        bundle = joblib.load(filepath)
        instance = cls(**bundle.get("params", {}))
        instance.model = bundle["model"]
        instance.threshold = bundle["threshold"]
        instance.feature_names_ = bundle["feature_names"]
        instance.is_fitted_ = True
        return instance
