"""Quick exploratory analysis of the raw PhiUSIIL dataset.

Run with: uv run python -m phishguard.data.eda
Outputs: reports/eda/summary.json and reports/eda/url_length.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RAW_PATH = Path("data/raw/PhiUSIIL_Phishing_URL_Dataset.csv")
OUT_DIR = Path("reports/eda")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        RAW_PATH,
        usecols=["URL", "label"],
        encoding="utf-8-sig",
    )

    # In PhiUSIIL: label 1 = legitimate, label 0 = phishing
    df["class"] = df["label"].map({1: "legitimate", 0: "phishing"})

    host_and_path = df["URL"].str.replace(r"^https?://", "", regex=True)

    df["url_length"] = df["URL"].str.len()
    df["is_https"] = df["URL"].str.startswith("https://")
    df["has_path"] = host_and_path.str.contains("/")

    summary = {
        "n_rows": len(df),
        "class_counts": df["class"].value_counts().to_dict(),
        "missing_values": int(df[["URL", "label"]].isna().sum().sum()),
        "duplicate_urls": int(df["URL"].duplicated().sum()),
        "median_url_length": (df.groupby("class")["url_length"].median().to_dict()),
        "share_https": (df.groupby("class")["is_https"].mean().round(3).to_dict()),
        "share_with_path": (df.groupby("class")["has_path"].mean().round(3).to_dict()),
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))

    # Plot URL length distribution by class
    fig, ax = plt.subplots(figsize=(7, 4))

    for name, group in df.groupby("class"):
        group["url_length"].clip(upper=150).plot.hist(
            bins=60,
            alpha=0.6,
            label=name,
            ax=ax,
        )

    ax.set_xlabel("URL length (clipped at 150)")
    ax.set_title("URL length by class")
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUT_DIR / "url_length.png", dpi=120)

    print(f"Saved report to {OUT_DIR}/")


if __name__ == "__main__":
    main()
