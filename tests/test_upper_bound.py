import pandas as pd

from phishguard.models.upper_bound import (
    dataset_features,
    with_dataset_features,
)


def test_dataset_features_keeps_only_numeric_columns():
    raw = pd.DataFrame(
        {
            "FILENAME": ["a.txt", "b.txt", "c.txt"],
            "URL": [
                "https://a.com",
                "https://b.com",
                "https://a.com",
            ],
            "Domain": ["a.com", "b.com", "a.com"],
            "TLD": ["com", "com", "com"],
            "Title": ["A", "B", "A"],
            "URLLength": [13, 13, 13],
            "NoOfImage": [5, 0, 5],
            "label": [1, 0, 1],
        }
    )

    features = dataset_features(raw)

    assert list(features.columns) == ["URLLength", "NoOfImage"]
    assert features.index.is_unique


def test_split_rows_get_the_features_of_their_url():
    features = pd.DataFrame(
        {"NoOfImage": [5, 0]},
        index=["https://a.com", "https://b.com"],
    )
    features.index.name = "URL"

    split = pd.DataFrame(
        {
            "url": ["https://b.com", "https://a.com"],
            "is_phishing": [1, 0],
        }
    )

    joined = with_dataset_features(split, features)

    assert joined["NoOfImage"].tolist() == [0, 5]
    assert joined["is_phishing"].tolist() == [1, 0]
