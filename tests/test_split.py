import pandas as pd

from phishguard.data.split import clean, split


def make_raw(n: int = 100) -> pd.DataFrame:
    """A small fake dataset with the same columns as the raw CSV."""
    return pd.DataFrame(
        {
            "URL": [f"https://site{i}.com" for i in range(n)],
            "label": [i % 2 for i in range(n)],
        }
    )


def test_clean_creates_is_phishing_from_label():
    df = clean(make_raw(4))

    assert list(df.columns) == ["url", "is_phishing"]

    # Raw label 1 (legitimate) becomes is_phishing 0.
    assert df["is_phishing"].tolist() == [1, 0, 1, 0]


def test_clean_removes_duplicates_and_empty_urls():
    raw = pd.DataFrame(
        {
            "URL": [
                "https://a.com",
                "https://a.com",
                " ",
            ],
            "label": [1, 1, 0],
        }
    )

    df = clean(raw)

    assert df["url"].tolist() == ["https://a.com"]


def test_split_sizes_and_no_overlap():
    df = clean(make_raw(200))

    train, valid, test = split(df)

    assert len(train) + len(valid) + len(test) == len(df)

    assert set(train["url"]).isdisjoint(test["url"])
    assert set(valid["url"]).isdisjoint(test["url"])


def test_split_is_reproducible():
    df = clean(make_raw(200))

    first = split(df, seed=42)[2]
    second = split(df, seed=42)[2]

    assert first["url"].tolist() == second["url"].tolist()
