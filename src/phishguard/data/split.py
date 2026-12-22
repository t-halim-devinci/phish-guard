"""Clean the raw dataset and split it into train / valid / test.

Run with: uv run python -m phishguard.data.split
Outputs: data/processed/train.csv, valid.csv, test.csv
Columns: url, is_phishing
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/raw/PhiUSIIL_Phishing_URL_Dataset.csv")
OUT_DIR = Path("data/processed")

SEED = 42
TEST_SIZE = 0.15
VALID_SIZE = 0.15


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Keep only the URL and the label, with our own column names."""
    df = pd.read_csv(
        path,
        usecols=["URL", "label"],
        encoding="utf-8-sig",
    )
    return clean(df)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, make the target explicit, drop empty and duplicate URLs."""
    df = df.rename(columns={"URL": "url"})

    # Raw label 1 = legitimate.
    # Our target: is_phishing 1 = phishing.
    df["is_phishing"] = 1 - df["label"]

    df = df[["url", "is_phishing"]]
    df = df.dropna()
    df = df[df["url"].str.strip() != ""]
    df = df.drop_duplicates(subset="url")

    return df.reset_index(drop=True)


def split(df: pd.DataFrame, seed: int = SEED):
    """Stratified split: 70% train, 15% valid, 15% test."""

    train_valid, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["is_phishing"],
        random_state=seed,
    )

    valid_share = VALID_SIZE / (1 - TEST_SIZE)

    train, valid = train_test_split(
        train_valid,
        test_size=valid_share,
        stratify=train_valid["is_phishing"],
        random_state=seed,
    )

    return train, valid, test


def main() -> None:
    df = load_raw()

    train, valid, test = split(df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, part in [
        ("train", train),
        ("valid", valid),
        ("test", test),
    ]:
        part.to_csv(OUT_DIR / f"{name}.csv", index=False)

        print(
            f"{name}: {len(part)} rows, "
            f"phishing share = {part['is_phishing'].mean():.3f}"
        )


if __name__ == "__main__":
    main()
