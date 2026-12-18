from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import FeatureHasher
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

from src.config import CATEGORICAL_FEATURES, HASH_DIM, NUMERIC_FEATURES, RANDOM_STATE


def _signed_log1p(values: np.ndarray) -> np.ndarray:
    """Apply signed log1p transform safely on skewed count features (handles negative values & NaNs)."""
    arr = values.astype(np.float64, copy=True)
    mask = ~np.isnan(arr)
    arr[mask] = np.sign(arr[mask]) * np.log1p(np.abs(arr[mask]))
    return arr


class CriteoNumericTransformer(BaseEstimator, TransformerMixin):
    """Signed log1p + median imputation with missingness indicators + optional scaling."""

    def __init__(self, columns: Optional[List[str]] = None, scale: bool = True):
        self.columns = columns
        self.scale = scale

    def fit(self, X: pd.DataFrame, y=None):
        cols = list(self.columns) if self.columns is not None else list(NUMERIC_FEATURES)
        self.columns_ = [c for c in cols if c in X.columns]
        arr = _signed_log1p(X[self.columns_].to_numpy(dtype=np.float64))
        self.imputer_ = SimpleImputer(strategy="median", add_indicator=True)
        imputed = self.imputer_.fit_transform(arr)
        if self.scale:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(imputed)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        arr = _signed_log1p(X[self.columns_].to_numpy(dtype=np.float64))
        imputed = self.imputer_.transform(arr)
        if self.scale:
            return self.scaler_.transform(imputed).astype(np.float32)
        return imputed.astype(np.float32)


class CriteoHashTransformer(BaseEstimator, TransformerMixin):
    """Fixed-width feature hashing for high-cardinality Criteo categorical tokens."""

    def __init__(self, columns: Optional[List[str]] = None, n_features: int = HASH_DIM):
        self.columns = columns
        self.n_features = n_features

    def fit(self, X: pd.DataFrame, y=None):
        cols = list(self.columns) if self.columns is not None else list(CATEGORICAL_FEATURES)
        self.columns_ = [c for c in cols if c in X.columns]
        self.hasher_ = FeatureHasher(n_features=self.n_features, input_type="string")
        return self

    def transform(self, X: pd.DataFrame):
        sub = X[self.columns_].fillna("__MISSING__").astype(str)
        tokens = (
            [f"{col}={val}" for col, val in zip(self.columns_, row)]
            for row in sub.itertuples(index=False, name=None)
        )
        return self.hasher_.transform(tokens)


class CriteoTreeFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Low-latency dense preprocessor combining numeric log-features, log-frequency, and OOF target encoding."""

    def __init__(self):
        self.num_cols = list(NUMERIC_FEATURES)
        self.cat_cols = list(CATEGORICAL_FEATURES)

    def fit(self, X: pd.DataFrame, y):
        # 1. Numeric transformer
        self.num_transformer_ = CriteoNumericTransformer(columns=self.num_cols, scale=False)
        self.num_transformer_.fit(X, y)

        # 2. Log-frequency maps (strictly on training data)
        self.freq_maps_: List[Dict[str, float]] = []
        cat_filled = X[self.cat_cols].fillna("__MISSING__").astype(str)
        for col in self.cat_cols:
            counts = cat_filled[col].value_counts()
            self.freq_maps_.append({str(k): float(np.log1p(v)) for k, v in counts.items()})

        # 3. Cross-validated TargetEncoder for training (OOF) + fast O(1) dict lookup for inference
        self.target_encoder_ = TargetEncoder(
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
            smooth="auto",
            target_type="binary",
        )
        self._train_te_cache_ = self.target_encoder_.fit_transform(cat_filled, y).astype(np.float32)
        self._fitted_len_ = len(X)

        self.global_prior_ = float(np.mean(y))
        self.te_maps_: List[Dict[str, float]] = []
        for cats, encs in zip(self.target_encoder_.categories_, self.target_encoder_.encodings_):
            self.te_maps_.append({str(k): float(v) for k, v in zip(cats, encs)})

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        # Fast path for single/small inference batches avoiding pandas Series overhead
        if n <= 32:
            num_arr = np.empty((n, len(self.num_cols)), dtype=np.float64)
            for j, col in enumerate(self.num_cols):
                vals = X[col].to_numpy(dtype=np.float64)
                num_arr[:, j] = vals
            num_arr = _signed_log1p(num_arr)
            num_out = self.num_transformer_.imputer_.transform(num_arr).astype(np.float32)

            freq_out = np.empty((n, len(self.cat_cols)), dtype=np.float32)
            te_out = np.empty((n, len(self.cat_cols)), dtype=np.float32)
            prior = self.global_prior_

            for j, col in enumerate(self.cat_cols):
                fmap = self.freq_maps_[j]
                tmap = self.te_maps_[j]
                col_vals = X[col].tolist()
                for i, raw_v in enumerate(col_vals):
                    token = "__MISSING__" if (raw_v is None or (isinstance(raw_v, float) and np.isnan(raw_v))) else str(raw_v)
                    freq_out[i, j] = fmap.get(token, 0.0)
                    te_out[i, j] = tmap.get(token, prior)

            return np.hstack([num_out, freq_out, te_out])

        # Vectorized batch path
        num_out = self.num_transformer_.transform(X)
        cat_filled = X[self.cat_cols].fillna("__MISSING__").astype(str)

        freq_out = np.zeros((n, len(self.cat_cols)), dtype=np.float32)
        te_out = np.full((n, len(self.cat_cols)), self.global_prior_, dtype=np.float32)
        for j, col in enumerate(self.cat_cols):
            series = cat_filled[col]
            freq_out[:, j] = series.map(self.freq_maps_[j]).fillna(0.0).to_numpy(dtype=np.float32)
            te_out[:, j] = series.map(self.te_maps_[j]).fillna(self.global_prior_).to_numpy(dtype=np.float32)

        return np.hstack([num_out, freq_out, te_out])

    def transform_train_oof(self, X_train: pd.DataFrame) -> np.ndarray:
        """Return out-of-fold target-encoded training matrix without target leakage."""
        num_out = self.num_transformer_.transform(X_train)
        cat_filled = X_train[self.cat_cols].fillna("__MISSING__").astype(str)
        freq_out = np.zeros((len(X_train), len(self.cat_cols)), dtype=np.float32)
        for j, col in enumerate(self.cat_cols):
            freq_out[:, j] = (
                cat_filled[col].map(self.freq_maps_[j]).fillna(0.0).to_numpy(dtype=np.float32)
            )
        return np.hstack([num_out, freq_out, self._train_te_cache_])

    def get_feature_names_out(self) -> List[str]:
        names = list(self.num_cols)
        ind = getattr(self.num_transformer_.imputer_, "indicator_", None)
        if ind is not None:
            for idx in ind.features_:
                names.append(f"{self.num_cols[idx]}_isna")
        names.extend([f"{c}_freq" for c in self.cat_cols])
        names.extend([f"{c}_te" for c in self.cat_cols])
        return names


def build_linear_preprocessor(hash_dim: int = HASH_DIM) -> ColumnTransformer:
    """Sparse preprocessing for Logistic Regression using Feature Hashing."""
    return ColumnTransformer(
        transformers=[
            ("num", CriteoNumericTransformer(scale=True), NUMERIC_FEATURES),
            ("cat_hash", CriteoHashTransformer(n_features=hash_dim), CATEGORICAL_FEATURES),
        ],
        sparse_threshold=1.0,
    )


def build_tree_preprocessor() -> CriteoTreeFeaturePreprocessor:
    """Fast dense preprocessor for LightGBM and XGBoost."""
    return CriteoTreeFeaturePreprocessor()
