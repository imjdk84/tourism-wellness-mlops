# checks that tourism.csv still has the columns we expect before anything downstream touches it
# also dumps a quick profile (dtypes, missing values, dupes, target split) for a sanity check

import os
import sys
import pandas as pd

DATA_PATH = "master_folder/data/tourism.csv"

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]

TARGET_COL = "ProdTaken"


def check_columns(df):
    cols = set(df.columns)
    expected = set(EXPECTED_COLUMNS)

    missing = expected - cols
    extra = cols - expected

    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if extra:
        print(f"warning - extra columns found: {sorted(extra)}")

    print("column check passed")


def summarize(df):
    print(f"\nrows: {df.shape[0]}, cols: {df.shape[1]}")

    print("\ndtypes:")
    print(df.dtypes)

    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing):
        print("\nmissing values:")
        print(missing)
    else:
        print("\nno missing values")

    print(f"\nduplicate rows: {df.duplicated().sum()}")

    if TARGET_COL in df.columns:
        print(f"\ntarget distribution ({TARGET_COL}):")
        print(df[TARGET_COL].value_counts(normalize=True).round(3))

    print("\nnumeric summary:")
    print(df.describe().T)


def main():
    if not os.path.exists(DATA_PATH):
        print(f"file not found: {DATA_PATH}")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"loaded {DATA_PATH}")

    check_columns(df)
    summarize(df)


if __name__ == "__main__":
    main()
