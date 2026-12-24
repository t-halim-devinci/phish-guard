from phishguard.features.url_features import FEATURE_NAMES, extract_features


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
