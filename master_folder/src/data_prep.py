# cleans the raw tourism data (drops ids, dedupes, fixes a couple label typos) and splits it
# writes train.csv / test.csv to data/processed so the training job can pick them up as an artifact

import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "master_folder/data/tourism.csv"
OUT_DIR = "master_folder/data/processed"
TARGET_COL = "ProdTaken"
DROP_COLS = ["CustomerID", "Unnamed: 0"]

TEST_SIZE = 0.2
SEED = 42


def clean(df):
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    n_before = len(df)
    df = df.drop_duplicates()
    print(f"dropped {n_before - len(df)} duplicate rows")

    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
    df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    num_cols = [c for c in df.select_dtypes(include="number").columns if c != TARGET_COL]
    for col in num_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    return df


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"raw shape: {df.shape}")

    df = clean(df)
    print(f"clean shape: {df.shape}")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    os.makedirs(OUT_DIR, exist_ok=True)

    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test

    train_df.to_csv(f"{OUT_DIR}/train.csv", index=False)
    test_df.to_csv(f"{OUT_DIR}/test.csv", index=False)

    print(f"train: {train_df.shape}, test: {test_df.shape}")


if __name__ == "__main__":
    main()
