"""Compare our URL features with the columns provided in the PhiUSIIL dataset.

Our extractor never reads these columns: it recomputes everything from the URL.
These tests check that both agree on real URLs. Skipped in CI (no data there).
"""

import pandas as pd
import pytest

from phishguard.features.url_features import extract_features_df

N_ROWS = 5000

COLUMNS = [
    "URL",
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "IsHTTPS",
    "NoOfDegitsInURL",
]


@pytest.fixture
def raw_and_ours(raw_data_path):
    raw = pd.read_csv(
        raw_data_path,
        usecols=COLUMNS,
        encoding="utf-8-sig",
        nrows=N_ROWS,
    )
    ours = extract_features_df(raw.rename(columns={"URL": "url"}))
    return raw, ours


def agreement(a: pd.Series, b: pd.Series) -> float:
    """Share of rows where both values are equal."""
    return float((a.to_numpy() == b.to_numpy()).mean())


@pytest.mark.parametrize(
    ("dataset_column", "our_feature"),
    [
        ("IsDomainIP", "has_ip_host"),
        ("IsHTTPS", "is_https"),
        ("DomainLength", "host_length"),
        ("TLDLength", "tld_length"),
        ("NoOfDegitsInURL", "n_digits"),
    ],
)
def test_feature_matches_dataset(raw_and_ours, dataset_column, our_feature):
    raw, ours = raw_and_ours
    assert agreement(raw[dataset_column], ours[our_feature]) >= 0.99


def test_subdomains_match_when_host_is_not_an_ip(raw_and_ours):
    # Known difference: for an IP host, the dataset counts the dots as
    # subdomains, while we use 0.
    raw, ours = raw_and_ours
    not_ip = raw["IsDomainIP"] == 0

    assert (
        agreement(
            raw.loc[not_ip, "NoOfSubDomain"],
            ours.loc[not_ip, "n_subdomains"],
        )
        >= 0.99
    )


def test_url_length_differs_by_at_most_one(raw_and_ours):
    # Known difference: the dataset's URLLength is often 1 less than len(url).
    raw, ours = raw_and_ours
    difference = (ours["url_length"] - raw["URLLength"]).abs()

    assert (difference <= 1).mean() >= 0.99
