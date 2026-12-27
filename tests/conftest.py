"""Shared pytest fixtures, available in every test file without importing them."""

from pathlib import Path

import pandas as pd
import pytest

RAW_DATA = Path("data/raw/PhiUSIIL_Phishing_URL_Dataset.csv")


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """A tiny processed-style dataset: no real data needed (works in CI)."""
    return pd.DataFrame(
        {
            "url": [
                "https://www.google.com",
                "https://www.wikipedia.org",
                "https://www.github.com",
                "http://paypal-verify-account.com/login",
                "http://192.168.10.5/secure/update",
                "http://free-gift.xyz/confirm?id=123",
            ],
            "is_phishing": [0, 0, 0, 1, 1, 1],
        }
    )


@pytest.fixture
def raw_data_path() -> Path:
    """Path to the real dataset. Skips the test if it was not pulled (e.g. in CI)."""
    if not RAW_DATA.exists():
        pytest.skip("raw data not available: run `uv run --env-file .env dvc pull`")
    return RAW_DATA
