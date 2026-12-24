"""Data contract on the real raw file. Runs locally, skipped in CI (no data there)."""

import pandas as pd


def test_raw_file_has_expected_columns(raw_data_path):
    df = pd.read_csv(raw_data_path, usecols=["URL", "label"], encoding="utf-8-sig", nrows=1000)
    assert list(df.columns) == ["URL", "label"]
    assert set(df["label"].unique()) <= {0, 1}
    assert df["URL"].notna().all()


def test_sample_fixture_is_balanced(sample_df):
    assert sample_df["is_phishing"].value_counts().tolist() == [3, 3]
