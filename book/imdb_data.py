# book/imdb_data.py
import pandas as pd
from datasets import load_dataset

RANDOM_STATE = 42


def load_imdb_split():
    """Load IMDB (stanfordnlp/imdb), keep the original train/test split, and drop duplicates.

    Returns train_df, test_df (columns: text, label) and a dict dedup_report.
    """
    raw_dataset = load_dataset("stanfordnlp/imdb")
    label_names = raw_dataset["train"].features["label"].names  # ['neg', 'pos']
    code_to_name = dict(enumerate(label_names))

    frames = {}
    for split_name in ("train", "test"):  # the "unsupervised" split has no labels
        frame = raw_dataset[split_name].to_pandas()
        frame["label"] = frame["label"].map(code_to_name)
        frames[split_name] = frame[["text", "label"]]
    train_df, test_df = frames["train"], frames["test"]

    report = {
        "train_rows_before": len(train_df),
        "test_rows_before": len(test_df),
    }

    # Same text with different labels is ambiguous: drop every copy (in each split and across splits).
    def conflicting_texts(frame):
        label_count = frame.groupby("text")["label"].nunique()
        return set(label_count[label_count > 1].index)

    conflict_train = conflicting_texts(train_df)
    conflict_test = conflicting_texts(test_df)
    merged = pd.concat([train_df.assign(split="train"), test_df.assign(split="test")])
    conflict_cross = conflicting_texts(merged)
    conflict_all = conflict_train | conflict_test | conflict_cross
    report["conflicting_label_texts"] = len(conflict_all)
    report["train_rows_dropped_conflicting_label"] = int(train_df["text"].isin(conflict_all).sum())
    report["test_rows_dropped_conflicting_label"] = int(test_df["text"].isin(conflict_all).sum())
    train_df = train_df[~train_df["text"].isin(conflict_all)]
    test_df = test_df[~test_df["text"].isin(conflict_all)]

    # Drop repeated reviews inside each split (keep the first copy).
    before = len(train_df)
    train_df = train_df.drop_duplicates(subset="text", keep="first")
    report["train_rows_dropped_duplicate"] = before - len(train_df)
    before = len(test_df)
    test_df = test_df.drop_duplicates(subset="text", keep="first")
    report["test_rows_dropped_duplicate"] = before - len(test_df)

    # A review present in both splits would leak the "exam question" into training: remove it from test.
    before = len(test_df)
    test_df = test_df[~test_df["text"].isin(set(train_df["text"]))]
    report["test_rows_dropped_in_train"] = before - len(test_df)

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    report["train_rows_after"] = len(train_df)
    report["test_rows_after"] = len(test_df)
    return train_df, test_df, report
