# book/adult_data.py
import numpy as np
import pandas as pd
from datasets import load_dataset, ClassLabel
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def decode_frame(frame, features):
    """Return a copy of frame where integer class codes are replaced by their text names."""
    decoded = frame.copy()
    for column_name, feature in features.items():
        if isinstance(feature, ClassLabel):
            code_to_name = dict(enumerate(feature.names))
            decoded[column_name] = frame[column_name].map(code_to_name)
    return decoded


def load_adult_split():
    """Load Adult Census Income, decode labels, and return a stratified 80/20 split."""
    raw_dataset = load_dataset("cestwc/census-income")
    train_frame = raw_dataset["train"].to_pandas()
    test_frame = raw_dataset["test"].to_pandas()

    train_decoded = decode_frame(train_frame, raw_dataset["train"].features)
    test_decoded = decode_frame(test_frame, raw_dataset["test"].features)

    full_data = pd.concat([train_decoded, test_decoded], ignore_index=True)
    full_data = full_data.replace("?", np.nan)

    features = full_data.drop(columns=["income"])
    target = full_data["income"]

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=RANDOM_STATE,
    )
    return X_train, X_test, y_train, y_test