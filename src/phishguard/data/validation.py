"""Validate the processed splits before training.

Run with: uv run python -m phishguard.data.validation
Outputs: reports/validation.json
Exits with code 1 if a split is invalid.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

PROCESSED_DIR = Path("data/processed")
REPORT_PATH = Path("reports/validation.json")


# The contract every split must respect
SCHEMA = pa.DataFrameSchema(
    {
        "url": pa.Column(
            str,
            checks=pa.Check.str_length(min_value=1),
            unique=True,
        ),
        "is_phishing": pa.Column(
            int,
            checks=pa.Check.isin([0, 1]),
        ),
    },
    strict=True,  # No extra columns allowed
)


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of problems. An empty list means the data is valid."""
    try:
        SCHEMA.validate(df, lazy=True)
        return []
    except pa.errors.SchemaErrors as err:
        return [f"{row.column}: {row.check}" for row in err.failure_cases.itertuples()]


def main() -> None:
    report = {}

    for name in ["train", "valid", "test"]:
        df = pd.read_csv(PROCESSED_DIR / f"{name}.csv")
        errors = validate(df)

        report[name] = {
            "rows": len(df),
            "phishing_share": round(float(df["is_phishing"].mean()), 3),
            "valid": not errors,
            "errors": errors[:20],
        }

        print(f"{name}: {'OK' if not errors else f'{len(errors)} problem(s)'}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2))

    if not all(part["valid"] for part in report.values()):
        sys.exit(1)  # Stop the pipeline if data is invalid


if __name__ == "__main__":
    main()
