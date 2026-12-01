from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "12_maternal_health_risk_train.csv"


def clean(raw_path=RAW):
    df = pd.read_csv(raw_path).drop_duplicates()
    df = df[df["HeartRate"] >= 40]  # HeartRate = 7 is a data-entry error
    df["RiskLevel"] = df["RiskLevel"].replace({"low risk": "not high risk", "mid risk": "not high risk"})
    return df.reset_index(drop=True)


def split(df):
    return train_test_split(df, test_size=0.2, stratify=df["RiskLevel"], random_state=42)


if __name__ == "__main__":
    train, val = split(clean())
    train.to_csv(DATA / "train_clean.csv", index=False)
    val.to_csv(DATA / "val_clean.csv", index=False)
    print("train:", train.shape, "val:", val.shape)
