"""Numeric feature extraction shared by the trained models."""

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

NON_FEATURE_COLS = {
    "Unnamed: 0.1", "Unnamed: 0", "sentence", "outlet", "topic", "type", "num_sent",
    "biased_words4", "text", "text_low", "pos", "lemma", "lemma_low", "tag", "dep",
    "label3", "label4", "label5", "ne_label"
}


def extract_features(df: pd.DataFrame, feature_cols: Optional[List[str]] = None) -> Tuple[np.ndarray, List[str]]:
    """Return the numeric feature matrix and its column names, without text, label and meta columns."""
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS and pd.api.types.is_numeric_dtype(df[c])]
    return df[feature_cols].fillna(0).values, feature_cols
