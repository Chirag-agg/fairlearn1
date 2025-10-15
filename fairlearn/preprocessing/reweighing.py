from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import pandas as pd

class Reweighing(BaseEstimator, TransformerMixin):
    """
    Reweighing Preprocessing Technique

    Adjusts sample weights to mitigate bias w.r.t. sensitive features.

    Parameters
    ----------
    sensitive_features : str
        Column name in X representing sensitive attribute.

    Attributes
    ----------
    sample_weights_ : np.ndarray
        Calculated sample weights after fitting.
    """

    def __init__(self, sensitive_features):
        self.sensitive_features = sensitive_features
        self.sample_weights_ = None

    def fit(self, X, y):
        """
        Compute weights for each sample based on sensitive_features and target.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix including sensitive_features column.
        y : array-like
            Target labels.
        """
        X = X.copy()
        if isinstance(y, pd.Series):
            y = y.values
        s = X[self.sensitive_features].values
        unique_s = np.unique(s)
        unique_y = np.unique(y)

        # Compute probabilities and weights
        total = len(y)
        pw = {}
        for s_val in unique_s:
            for y_val in unique_y:
                mask = (s == s_val) & (y == y_val)
                pw[(s_val, y_val)] = (np.sum(s == s_val) * np.sum(y == y_val)) / (total * np.sum(mask)) \
                    if np.sum(mask) > 0 else 1.0

        # Assign weights
        self.sample_weights_ = np.array([pw[(s[i], y[i])] for i in range(total)])
        return self

    def transform(self, X, y=None):
        """
        Return X, y, and sample_weights_ for reweighting.

        Parameters
        ----------
        X : pd.DataFrame
        y : array-like, optional

        Returns
        -------
        X : pd.DataFrame
        y : array-like
        sample_weights : np.ndarray
        """
        if self.sample_weights_ is None:
            raise ValueError("Fit the estimator before calling transform.")
        return X, y, self.sample_weights_
