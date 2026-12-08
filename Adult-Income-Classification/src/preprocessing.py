
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder

from data_loader import CATEGORICAL_FEATURES, NUMERIC_FEATURES

UNKNOWN_CATEGORY = "Unknown"
CAPITAL_FEATURES = ["capital.gain", "capital.loss"]
SMOOTH_NUMERIC_FEATURES = [col for col in NUMERIC_FEATURES if col not in CAPITAL_FEATURES]


UNKNOWN = UNKNOWN_CATEGORY
SMOOTH_NUMERIC = SMOOTH_NUMERIC_FEATURES


def _make_categorical_imputer() -> SimpleImputer:

    return SimpleImputer(strategy="constant", fill_value=UNKNOWN_CATEGORY)


class SafeOrdinalEncoder(BaseEstimator, TransformerMixin):


    def fit(self, X, y=None):
        self.enc_ = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.int64,
        )
        self.enc_.fit(X)
        self.n_categories_ = np.array([len(cats) for cats in self.enc_.categories_])
        return self

    def transform(self, X):
        encoded = self.enc_.transform(X).astype(np.int64)
        for col_idx in range(encoded.shape[1]):
            unseen_mask = encoded[:, col_idx] == -1
            encoded[unseen_mask, col_idx] = self.n_categories_[col_idx]
        return encoded

    def get_feature_names_out(self, input_features=None):
        return self.enc_.get_feature_names_out(input_features)


class ZeroInflatedDiscretizer(BaseEstimator, TransformerMixin):


    def __init__(self, n_bins: int = 4):
        self.n_bins = n_bins

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.edges_ = []
        n_bins_per_col = []


        quantile_probs = np.linspace(0, 1, self.n_bins + 1)[1:-1]

        for col_idx in range(arr.shape[1]):
            positive_vals = arr[arr[:, col_idx] > 0, col_idx]
            if len(positive_vals) > 0:
                edges = np.unique(np.quantile(positive_vals, quantile_probs))
            else:
                edges = np.array([])

            self.edges_.append(edges)

            n_bins_per_col.append(len(edges) + 2)

        self.n_bins_ = np.array(n_bins_per_col)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        result = np.zeros(arr.shape, dtype=np.int64)

        for col_idx, edges in enumerate(self.edges_):
            positive_mask = arr[:, col_idx] > 0
            bin_ids = 1 + np.searchsorted(edges, arr[positive_mask, col_idx], side="right")
            result[positive_mask, col_idx] = bin_ids

        return result

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_dt_preprocessor() -> ColumnTransformer:

    categorical_pipe = Pipeline([
        ("impute", _make_categorical_imputer()),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])


def build_cnb_preprocessor(n_bins: int = 10) -> ColumnTransformer:


    numeric_discretizer = KBinsDiscretizer(
        n_bins=n_bins,
        encode="ordinal",
        strategy="quantile",
        dtype=np.float64,
    )
    categorical_pipe = Pipeline([
        ("impute", _make_categorical_imputer()),
        ("ordinal", SafeOrdinalEncoder()),
    ])
    return ColumnTransformer([
        ("num", numeric_discretizer, SMOOTH_NUMERIC_FEATURES),
        ("capital", ZeroInflatedDiscretizer(), CAPITAL_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])


def build_gnb_preprocessor() -> ColumnTransformer:

    return ColumnTransformer([
        ("num", "passthrough", NUMERIC_FEATURES),
    ])


def cnb_min_categories(fitted_preprocessor: ColumnTransformer) -> np.ndarray:

    num_bins = fitted_preprocessor.named_transformers_["num"].n_bins_
    capital_bins = fitted_preprocessor.named_transformers_["capital"].n_bins_
    cat_encoder = fitted_preprocessor.named_transformers_["cat"].named_steps["ordinal"]

    cat_bins = cat_encoder.n_categories_ + 1
    return np.concatenate([num_bins, capital_bins, cat_bins]).astype(int)
