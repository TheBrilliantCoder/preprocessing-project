# book/tabular_prep.py
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer

from adult_data import RANDOM_STATE


UNKNOWN_COLUMNS = ["workclass", "occupation"]   # missing is informative -> constant label
MODE_COLUMNS = ["native-country"]               # missing is uninformative -> most frequent value


def _fill_unknown(frame):
    """Copy of frame with the constant-label rules of impute_adult applied (nothing learned from data)."""
    result = frame.copy()
    # occupation first: the structural rule needs the ORIGINAL workclass (before it is filled)
    structural = frame["occupation"].isna() & (frame["workclass"] == "Never-worked")
    result["occupation"] = frame["occupation"].mask(structural, "Not-applicable").fillna("Unknown")
    result["workclass"] = frame["workclass"].fillna("Unknown")
    return result


def impute_adult(X_train, X_test):
    """Fill the real missing values of Adult (all in categorical columns); learn only from X_train.

    workclass      -> "Unknown"
    occupation     -> "Not-applicable" when workclass == "Never-worked" (structural), otherwise "Unknown"
    native-country -> most frequent value in X_train

    Returns (X_train_imputed, X_test_imputed, learned_values); learned_values = {"modes": {column: value}}.
    """
    learned_values = {"modes": {}}

    X_train_imputed = _fill_unknown(X_train)
    X_test_imputed = _fill_unknown(X_test)

    for column_name in MODE_COLUMNS:
        mode_value = X_train[column_name].mode()[0]       # learned on train only
        learned_values["modes"][column_name] = mode_value
        X_train_imputed[column_name] = X_train_imputed[column_name].fillna(mode_value)
        X_test_imputed[column_name] = X_test_imputed[column_name].fillna(mode_value)

    return X_train_imputed, X_test_imputed, learned_values


NUMERIC_COLUMNS = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CAP_QUANTILES = (0.01, 0.99)    # capping thresholds: 1st and 99th percentile of each numeric column


def handle_outliers(X_train, X_test, y_train):
    """Cap (winsorize) the numeric columns at the train 1st/99th percentiles; no row is ever removed.

    The thresholds are learned on X_train only and applied to both frames; categorical columns are untouched.

    Returns (X_train_clean, X_test_clean, y_train_clean, learned_values);
    learned_values = {"lower": {column: value}, "upper": {column: value}}.
    """
    numeric_columns = X_train.select_dtypes(include="number").columns.tolist()
    lower = X_train[numeric_columns].quantile(CAP_QUANTILES[0])      # learned on train only
    upper = X_train[numeric_columns].quantile(CAP_QUANTILES[1])

    X_train_clean = X_train.copy()
    X_test_clean = X_test.copy()
    X_train_clean[numeric_columns] = X_train[numeric_columns].clip(lower=lower, upper=upper, axis=1)
    X_test_clean[numeric_columns] = X_test[numeric_columns].clip(lower=lower, upper=upper, axis=1)

    learned_values = {"lower": lower.to_dict(), "upper": upper.to_dict()}
    return X_train_clean, X_test_clean, y_train.copy(), learned_values


def make_numeric_scaler(columns=None):
    """Return an UNFITTED ColumnTransformer that scales the 6 numeric columns of Adult, one scaler per column.

    columns=None (default) uses all 6 numeric columns. A list restricts it to those columns (chapter 3,
    feature selection); the list must contain at least one numeric column.

    age, fnlwgt, education-num, hours-per-week -> QuantileTransformer(uniform, random_state=RANDOM_STATE)
    capital-gain, capital-loss                 -> MinMaxScaler (more than 90% zeros: keep 0 as 0)

    Output columns keep the original order of the numeric columns. Categorical columns are dropped
    (remainder="drop"): combine this with an encoder in chapter 3.
    The caller must fit it on train only; output is a pandas DataFrame with the original column names.
    """
    def quantile_uniform():
        return QuantileTransformer(output_distribution="uniform", random_state=RANDOM_STATE)

    steps = [
        ("age", quantile_uniform(), ["age"]),
        ("fnlwgt", quantile_uniform(), ["fnlwgt"]),
        ("education-num", quantile_uniform(), ["education-num"]),
        ("capital-gain", MinMaxScaler(), ["capital-gain"]),
        ("capital-loss", MinMaxScaler(), ["capital-loss"]),
        ("hours-per-week", quantile_uniform(), ["hours-per-week"]),
    ]
    if columns is not None:
        steps = [step for step in steps if step[0] in set(columns)]   # keeps the original order
    return ColumnTransformer(steps, verbose_feature_names_out=False).set_output(transform="pandas")


# ---------------------------------------------------------------------------------------------
# Chapter 3: categorical encoders (the allowed libraries have no Binary / Frequency encoder)
# ---------------------------------------------------------------------------------------------
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class BinaryEncoder(BaseEstimator, TransformerMixin):
    """Binary encoding: label -> integer code -> its bits, one output column per bit.

    Codes start at 1 (code 0 is reserved for labels never seen in fit), so a column with K labels
    needs ceil(log2(K + 1)) bits. An unseen label at transform time gets code 0, i.e. all bits 0.
    Works on a DataFrame with one or more columns; learns only in fit (call fit on train only).
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = X.columns.tolist()
        self.code_maps_ = {}
        self.n_bits_ = {}
        for column_name in self.columns_:
            labels = sorted(X[column_name].dropna().unique())
            self.code_maps_[column_name] = {label: code for code, label in enumerate(labels, start=1)}
            self.n_bits_[column_name] = max(1, int(len(labels)).bit_length())   # bits needed for max code K
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        parts = []
        for column_name in self.columns_:
            codes = X[column_name].map(self.code_maps_[column_name]).fillna(0).astype(int).to_numpy()
            n_bits = self.n_bits_[column_name]
            # bit b of each code: (code >> b) & 1, most significant bit first
            bits = [(codes >> b) & 1 for b in range(n_bits - 1, -1, -1)]
            parts.append(np.column_stack(bits))
        return np.hstack(parts).astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.array(
            [f"{c}_bit{b}" for c in self.columns_ for b in range(self.n_bits_[c] - 1, -1, -1)], dtype=object
        )


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Frequency encoding: each label -> its relative frequency in the data given to fit.

    An unseen label at transform time gets 0. Output has one column per input column.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = X.columns.tolist()
        self.frequencies_ = {c: X[c].value_counts(normalize=True).to_dict() for c in self.columns_}
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        columns = [X[c].map(self.frequencies_[c]).fillna(0.0).to_numpy(dtype=float) for c in self.columns_]
        return np.column_stack(columns)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_freq" for c in self.columns_], dtype=object)


HIGH_CARDINALITY_COLUMNS = ["native-country"]    # the only categorical column with more than 20 labels (41)
LOW_CARDINALITY_COLUMNS = ["workclass", "marital-status", "occupation", "relationship", "race", "sex"]


class DropColumns(BaseEstimator, TransformerMixin):
    """Drop columns by name from a DataFrame (a name that is absent is an error: fail loudly)."""

    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise ValueError(f"columns to drop not found: {missing}")
        self.kept_columns_ = [c for c in X.columns if c not in set(self.columns)]
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.kept_columns_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.kept_columns_, dtype=object)


# After encoding, these two columns are exact copies of other columns (impute_adult labels the same rows in both):
#   occupation_Unknown        == workclass_Unknown       (2233 train rows)
#   occupation_Not-applicable == workclass_Never-worked  (8 train rows)
DUPLICATE_COLUMNS = ["occupation_Unknown", "occupation_Not-applicable"]


def make_categorical_encoder(columns=None):
    """Return an UNFITTED transformer that encodes the 7 categorical columns of Adult (chapter 3 choice).

    workclass, marital-status, occupation, relationship, race, sex -> One-Hot with drop="first"
    native-country (41 labels)                                      -> BinaryEncoder (6 bit columns)
    then drop occupation_Unknown and occupation_Not-applicable: they duplicate workclass_Unknown and
    workclass_Never-worked exactly (same rows), which makes the VIF infinite; no information is lost.

    columns=None (default) uses all 7 categorical columns. A list restricts the encoder to those columns
    (chapter 3, feature selection); it must contain at least one categorical column. The two duplicate
    columns are dropped only when BOTH workclass and occupation are present (otherwise they are not copies).

    Unseen labels at transform time become all zeros. Output is a DataFrame (49 columns with the 6 numeric
    ones when columns=None): put it next to make_numeric_scaler() in an outer ColumnTransformer, and fit on
    train only.
    """
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    keep = set(LOW_CARDINALITY_COLUMNS + HIGH_CARDINALITY_COLUMNS) if columns is None else set(columns)
    low_columns = [c for c in LOW_CARDINALITY_COLUMNS if c in keep]
    high_columns = [c for c in HIGH_CARDINALITY_COLUMNS if c in keep]

    transformers = []
    if low_columns:
        transformers.append(
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), low_columns)
        )
    if high_columns:
        transformers.append(("binary", BinaryEncoder(), high_columns))
    encoder = ColumnTransformer(transformers, verbose_feature_names_out=False).set_output(transform="pandas")

    duplicates = DUPLICATE_COLUMNS if {"workclass", "occupation"} <= keep else []
    return Pipeline([("encode", encoder), ("drop_duplicates", DropColumns(duplicates))])


# Chapter 3, feature selection (step 07): top-9 attributes of the Gradient Boosting ranking, the smallest (method, k)
# whose 5-fold F1 (LogisticRegression pipeline, train) is within 1 std of the best F1 over all methods and k.
# Dropped: fnlwgt, race, sex, native-country. Order = ranking order (best first); see book/03_encoding_selection_tabular.ipynb, section 2.
SELECTED_FEATURES = [
    "relationship", "capital-gain", "education-num", "age", "capital-loss",
    "hours-per-week", "marital-status", "occupation", "workclass",
]


# ---------------------------------------------------------------------------------------------
# Chapter 3, step 10: reusable pipeline (raw Adult features in, predictions out)
# ---------------------------------------------------------------------------------------------
class AdultImputer(BaseEstimator, TransformerMixin):
    """Sklearn transformer around impute_adult(): same rules, but the mode is learned in fit.

    fit(X)       learns the most frequent value of each MODE_COLUMNS column (native-country) from X only.
    transform(X) workclass/occupation -> "Unknown" / "Not-applicable" (constant labels), mode columns -> learned mode.
    Input and output are DataFrames with the same columns; X is never modified in place.
    """

    def fit(self, X, y=None):
        self.modes_ = {c: X[c].mode()[0] for c in MODE_COLUMNS}      # learned on the fit data only
        return self

    def transform(self, X):
        result = _fill_unknown(X)                                     # shared with impute_adult
        for column_name, mode_value in self.modes_.items():
            result[column_name] = result[column_name].fillna(mode_value)
        return result


class Winsorizer(BaseEstimator, TransformerMixin):
    """Cap numeric columns at the fit-data quantiles CAP_QUANTILES (1st/99th percentile); no row is removed.

    Same rule as handle_outliers(), as a transformer: fit learns lower_/upper_ per numeric column,
    transform clips with them. Categorical columns pass through untouched.
    """

    def fit(self, X, y=None):
        self.numeric_columns_ = X.select_dtypes(include="number").columns.tolist()
        self.lower_ = X[self.numeric_columns_].quantile(CAP_QUANTILES[0])    # learned on the fit data only
        self.upper_ = X[self.numeric_columns_].quantile(CAP_QUANTILES[1])
        return self

    def transform(self, X):
        result = X.copy()
        result[self.numeric_columns_] = X[self.numeric_columns_].clip(lower=self.lower_, upper=self.upper_, axis=1)
        return result


def make_tabular_pipeline(model=None):
    """Return an UNFITTED Pipeline: RAW Adult features (14 columns, with NaN) -> predictions.

    1. AdultImputer      fill missing values (mode learned on train)
    2. Winsorizer        cap numeric columns at train 1st/99th percentiles
    3. "features"        ColumnTransformer; keeps only SELECTED_FEATURES (the other columns, education, fnlwgt,
                         race, sex, native-country, are dropped by remainder="drop"), then
                         make_numeric_scaler(selected numeric) + make_categorical_encoder(selected categorical)
    4. model             model=None -> LogisticRegression(max_iter=1000, class_weight="balanced")

    Every step learns only in fit(); call fit on train only, then predict / predict_proba on anything.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    numeric_selected = [c for c in SELECTED_FEATURES if c in NUMERIC_COLUMNS]
    categorical_selected = [c for c in SELECTED_FEATURES if c not in NUMERIC_COLUMNS]
    features = ColumnTransformer(
        [
            ("num", make_numeric_scaler(numeric_selected), numeric_selected),
            ("cat", make_categorical_encoder(categorical_selected), categorical_selected),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    if model is None:
        model = LogisticRegression(max_iter=1000, class_weight="balanced")
    return Pipeline([
        ("imputer", AdultImputer()),
        ("winsorizer", Winsorizer()),
        ("features", features),
        ("model", model),
    ])
