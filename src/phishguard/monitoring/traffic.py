"""Send realistic traffic to the API, so Prometheus and Grafana have something to show.

URLs come from the test set (never seen in training). Run with the API reachable,
e.g. through `kubectl port-forward` on port 8002:
    uv run python -m phishguard.monitoring.traffic --n 300
    uv run python -m phishguard.monitoring.traffic --phishing-share 0.9
"""

import argparse
import json
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

TEST_PATH = Path("data/processed/test.csv")


def make_batch(
    df: pd.DataFrame,
    n: int,
    phishing_share: float,
    seed: int = 42,
) -> list[str]:
    """n URLs from df, with the requested share of phishing URLs, in random order."""
    n_phishing = round(n * phishing_share)

    phishing = df[df["is_phishing"] == 1].sample(
        n_phishing,
        replace=True,
        random_state=seed,
    )

    legit = df[df["is_phishing"] == 0].sample(
        n - n_phishing,
        replace=True,
        random_state=seed,
    )

    return pd.concat([phishing, legit])["url"].sample(frac=1, random_state=seed).tolist()


def send(
    api: str,
    url: str,
    timeout: float = 5,
) -> tuple[int, dict | None]:
    """POST one URL to /predict. Returns (HTTP status, JSON body); status 0 = no answer."""

    request = urllib.request.Request(
        f"{api}/predict",
        data=json.dumps({"url": url}).encode(),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())

    except urllib.error.HTTPError as error:
        # 4xx / 5xx answered by the API.
        return error.code, None

    except OSError:
        # Connection refused, timeout, etc.
        return 0, None


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--api",
        default="http://127.0.0.1:8002",
        help="base URL of the API",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=300,
        help="number of requests",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=10,
        help="requests per second",
    )
    parser.add_argument(
        "--phishing-share",
        type=float,
        default=0.43,
        help="0.43 = like the data",
    )
    parser.add_argument(
        "--invalid-share",
        type=float,
        default=0.02,
        help="bad inputs (422)",
    )

    args = parser.parse_args()

    urls = make_batch(
        pd.read_csv(TEST_PATH),
        args.n,
        args.phishing_share,
    )

    n_invalid = round(args.n * args.invalid_share)
    urls[:n_invalid] = [" "] * n_invalid

    statuses = Counter()
    predictions = Counter()
    versions = Counter()

    for i, url in enumerate(urls, start=1):
        status, body = send(args.api, url)
        statuses[status] += 1

        if body:
            predictions["phishing" if body["is_phishing"] else "legit"] += 1

            versions[body["model_version"]] += 1

        if i % 50 == 0:
            print(f"{i}/{len(urls)} sent, status codes: {dict(statuses)}")

        time.sleep(1 / args.rate)

    print(f"status codes: {dict(statuses)}     (0 = no answer)")
    print(f"predictions: {dict(predictions)}")
    print(f"model versions seen: {dict(versions)}")


if __name__ == "__main__":
    main()
