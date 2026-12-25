from typing import Union, Optional, Dict, List
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


def _lexicon_hits(X: pd.DataFrame, columns: List[str]) -> np.ndarray:
    """Return 1 for each word that is flagged in any of the lexicon columns, else 0."""
    missing = [c for c in columns if c not in X.columns]
    if missing:
        raise ValueError(f"Lexicon columns {missing} not found in input DataFrame.")
    return (X[columns] == 1).any(axis=1).astype(int).values


class BaseBaseline(BaseEstimator, ClassifierMixin):
    """Abstract base class for heuristic and lexicon-based bias detection baselines."""

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Optional[Union[pd.Series, np.ndarray]] = None):
        """Fit method (mostly a no-op for rule-based models)."""
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        preds = self.predict(X)
        probs = np.zeros((len(preds), 2))
        probs[:, 1] = preds
        probs[:, 0] = 1 - preds
        return probs


class RandomBaselineClassifier(BaseBaseline):
    """
    Baseline 1 (B1): Purely Random Classifier.
    Predicts whether a word is bias-inducing with uniform random guessing (p=0.5).
    Replicates the B1 baseline from Table 7 of Spinde et al. (2021).
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        rng = np.random.RandomState(self.random_state)
        n_samples = len(X)
        return rng.randint(0, 2, size=n_samples)


class NegativeSentimentBaselineClassifier(BaseBaseline):
    """
    Baseline 2 (B2): Negative Sentiment Lexicon Classifier.
    Flags words as biased if they appear in the negative sentiment lexicon.
    Replicates the B2 baseline from Table 7 of Spinde et al. (2021).
    """

    def __init__(self, feature_col: str = "negative_conc"):
        self.feature_col = feature_col

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _lexicon_hits(X, [self.feature_col])


class SentimentPolarityBaselineClassifier(BaseBaseline):
    """
    Baseline 3 (B3): Positive + Negative Polarity Lexicon Classifier.
    Flags words as biased if they appear in either the negative OR positive sentiment lexicon.
    Replicates the B3 baseline from Table 7 of Spinde et al. (2021).
    """

    def __init__(self, neg_col: str = "negative_conc", pos_col: str = "positive_conc"):
        self.neg_col = neg_col
        self.pos_col = pos_col

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _lexicon_hits(X, [self.neg_col, self.pos_col])


class SemiAutomatedBiasLexiconBaselineClassifier(BaseBaseline):
    """
    Baseline 4 (B4): Semi-Automated Bias Lexicon Classifier.
    Flags words as biased if they occur in the semi-automated domain-specific bias lexicon
    extracted from HuffPost and Breitbart Word2Vec embeddings (Section 3.3).
    Replicates the B4 baseline from Table 7 of Spinde et al. (2021).
    """

    def __init__(self, feature_col: str = "bias_lexicon"):
        self.feature_col = feature_col

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _lexicon_hits(X, [self.feature_col])


def get_paper_baselines(random_state: int = 42) -> Dict[str, BaseBaseline]:
    """Factory creating all four baseline models defined in Spinde et al. (2021)."""
    return {
        "B1: Random Classifier": RandomBaselineClassifier(random_state=random_state),
        "B2: Negative Sentiment Lexicon": NegativeSentimentBaselineClassifier(),
        "B3: Sentiment Polarity Lexicon": SentimentPolarityBaselineClassifier(),
        "B4: Semi-Automated Bias Lexicon": SemiAutomatedBiasLexiconBaselineClassifier(),
    }
