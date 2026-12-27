import pandas as pd
import pytest

from phishguard.features.url_features import (
    FEATURE_NAMES,
    extract_features,
    extract_features_df,
    make_feature_transformer,
)


def test_returns_all_features_in_order():
    features = extract_features("https://www.example.com")
    assert list(features) == FEATURE_NAMES


def test_simple_legitimate_url():
    f = extract_features("https://www.example.com")
    assert f["is_https"] == 1
    assert f["has_www"] == 1
    assert f["has_ip_host"] == 0
    assert f["n_subdomains"] == 1  # "www"
    assert f["tld_length"] == 3  # "com"
    assert f["path_length"] == 0


def test_ip_address_as_host():
    f = extract_features("http://192.168.0.1/login")
    assert f["has_ip_host"] == 1
    assert f["n_subdomains"] == 0
    assert f["is_https"] == 0


def test_suspicious_words_and_at_symbol():
    f = extract_features("http://paypal-verify.com/login@secure")
    assert f["n_suspicious_words"] == 4  # paypal, verify, login, secure
    assert f["n_at"] == 1
    assert f["n_hyphens"] == 1


def test_url_without_scheme_still_finds_host():
    f = extract_features("www.example.com/path")
    assert f["host_length"] == len("www.example.com")
    assert f["path_length"] == len("/path")


def test_url_inside_query_still_finds_host():
    f = extract_features("example.com/?next=http://x.com")
    assert f["host_length"] == len("example.com")


def test_entropy_is_zero_for_repeated_character():
    assert extract_features("aaaa")["entropy"] == 0.0


@pytest.mark.parametrize("url", ["", "   ", "not a url", "http://", "http://[abc"])
def test_odd_inputs_do_not_crash(url):
    features = extract_features(url)
    assert all(isinstance(value, (int, float)) for value in features.values())


def test_dataframe_version_and_transformer():
    X = pd.DataFrame({"url": ["https://www.a.com", "http://1.2.3.4/x"]})
    out = extract_features_df(X)
    assert out.shape == (2, len(FEATURE_NAMES))
    assert make_feature_transformer().fit_transform(X).equals(out)
