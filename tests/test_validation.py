import pandas as pd

from phishguard.data.validation import validate


def test_valid_data_has_no_errors():
    df = pd.DataFrame(
        {
            "url": ["https://a.com", "http://b.org"],
            "is_phishing": [0, 1],
        }
    )
    assert validate(df) == []


def test_wrong_label_is_detected():
    df = pd.DataFrame(
        {
            "url": ["https://a.com"],
            "is_phishing": [2],
        }
    )
    assert validate(df) != []


def test_duplicate_url_is_detected():
    df = pd.DataFrame(
        {
            "url": ["https://a.com", "https://a.com"],
            "is_phishing": [0, 0],
        }
    )
    assert validate(df) != []


def test_empty_url_is_detected():
    df = pd.DataFrame(
        {
            "url": [""],
            "is_phishing": [0],
        }
    )
    assert validate(df) != []
