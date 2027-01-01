from phishguard.monitoring.traffic import make_batch, send


def test_batch_has_the_requested_size_and_phishing_share(sample_df):
    urls = make_batch(sample_df, n=10, phishing_share=0.8)

    phishing_urls = set(sample_df.loc[sample_df["is_phishing"] == 1, "url"])

    assert len(urls) == 10
    assert sum(url in phishing_urls for url in urls) == 8


def test_send_reports_status_0_when_the_api_is_down():
    status, body = send(
        "http://127.0.0.1:9",
        "https://www.google.com",
        timeout=1,
    )

    assert (status, body) == (0, None)
