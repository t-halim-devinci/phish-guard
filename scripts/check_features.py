import pandas as pd

from phishguard.features.url_features import extract_features_df

raw = pd.read_csv(
    "data/raw/PhiUSIIL_Phishing_URL_Dataset.csv",
    usecols=["URL", "label"],
    encoding="utf-8-sig",
)
sample = raw.sample(5000, random_state=0).rename(columns={"URL": "url"})
features = extract_features_df(sample)
features["class"] = sample["label"].map({1: "legitimate", 0: "phishing"}).values
print(features.groupby("class").mean().T.round(2))
