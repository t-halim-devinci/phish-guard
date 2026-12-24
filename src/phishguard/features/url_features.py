"""Turn a raw URL string into numeric features.

The SAME code is used for training and by the API, so the model always
receives features computed the same way (no training/serving skew).
"""

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlparse

import pandas as pd
from sklearn.preprocessing import FunctionTransformer

SUSPICIOUS_WORDS = [
    "login", "verify", "account", "update", "secure",
    "bank", "paypal", "signin", "password", "confirm",
]  # fmt: skip

FEATURE_NAMES = [
    "url_length",
    "host_length",
    "path_length",
    "query_length",
    "n_dots",
    "n_hyphens",
    "n_digits",
    "n_at",
    "n_slashes",
    "n_special_chars",
    "digit_ratio",
    "n_subdomains",
    "has_ip_host",
    "is_https",
    "has_www",
    "tld_length",
    "entropy",
    "n_suspicious_words",
]


def _parse(url: str):
    """urlparse needs a scheme to find the host, so add one if missing."""
    if not re.match(r"[a-z][a-z0-9+.-]*://", url):
        url = "http://" + url
    return urlparse(url)


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _entropy(text: str) -> float:
    """Shannon entropy: random-looking strings have a higher value."""
    if not text:
        return 0.0
    counts = Counter(text)
    return -sum(c / len(text) * math.log2(c / len(text)) for c in counts.values())


def extract_features(url: str) -> dict:
    """Compute all features for one URL. Returns {feature_name: number}."""
    url = url.strip()
    lower = url.lower()
    try:
        parsed = _parse(lower)
        host = parsed.hostname or ""
    except ValueError:  # malformed URL, e.g. an unclosed "["
        parsed = urlparse("")
        host = ""
    host_parts = host.split(".") if host else []
    is_ip = _is_ip(host)

    return {
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(parsed.path),
        "query_length": len(parsed.query),
        "n_dots": url.count("."),
        "n_hyphens": url.count("-"),
        "n_digits": sum(ch.isdigit() for ch in url),
        "n_at": url.count("@"),
        "n_slashes": url.count("/"),
        "n_special_chars": sum(not ch.isalnum() for ch in url),
        "digit_ratio": sum(ch.isdigit() for ch in url) / len(url) if url else 0.0,
        "n_subdomains": 0 if is_ip else max(len(host_parts) - 2, 0),
        "has_ip_host": int(is_ip),
        "is_https": int(lower.startswith("https://")),
        "has_www": int(host.startswith("www.")),
        "tld_length": 0 if is_ip or not host_parts else len(host_parts[-1]),
        "entropy": round(_entropy(lower), 4),
        "n_suspicious_words": sum(word in lower for word in SUSPICIOUS_WORDS),
    }


def extract_features_df(X: pd.DataFrame) -> pd.DataFrame:
    """Apply extract_features to the 'url' column of a DataFrame."""
    rows = [extract_features(str(url)) for url in X["url"]]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


def make_feature_transformer() -> FunctionTransformer:
    """sklearn step: DataFrame with a 'url' column -> feature DataFrame.

    Used as the first step of the model Pipeline in Phase 2.
    """
    return FunctionTransformer(extract_features_df)
