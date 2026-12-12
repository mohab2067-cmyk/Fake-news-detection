"""
Download the ISOT Fake News dataset and build the project's fixed splits.

Usage (from the repo root):
    python data/prepare_data.py                 # default: 6,000-article subset (fast)
    python data/prepare_data.py --subset 0      # use the full cleaned dataset

Outputs:
    data/processed/train.csv   (70 %)
    data/processed/val.csv     (15 %)
    data/processed/test.csv    (15 %)

Every team member runs this script with the SAME seed, so every model is trained
and tested on exactly the same split (fair comparison rule).

Dataset source:
    ISOT Fake News Dataset (University of Victoria)
    Kaggle mirror: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
    Files: Fake.csv (fake news), True.csv (real news, mostly Reuters)
"""
import argparse
import os
import shutil
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.preprocessing import build_input  # noqa: E402

SEED = 42
RAW_DIR = os.path.join(ROOT, "data", "raw")
OUT_DIR = os.path.join(ROOT, "data", "processed")
KAGGLE_ID = "clmentbisaillon/fake-and-real-news-dataset"


def get_raw_files():
    """Return paths of Fake.csv and True.csv (download with kagglehub if missing)."""
    fake = os.path.join(RAW_DIR, "Fake.csv")
    true = os.path.join(RAW_DIR, "True.csv")
    if os.path.exists(fake) and os.path.exists(true):
        return fake, true
    print("Raw files not found in data/raw -> downloading from Kaggle with kagglehub ...")
    try:
        import kagglehub
    except ImportError:
        raise SystemExit("Install kagglehub (pip install kagglehub) or put Fake.csv and True.csv in data/raw/")
    path = kagglehub.dataset_download(KAGGLE_ID)
    os.makedirs(RAW_DIR, exist_ok=True)
    for name in ("Fake.csv", "True.csv"):
        src = None
        for dirpath, _, files in os.walk(path):
            if name in files:
                src = os.path.join(dirpath, name)
        if src is None:
            raise SystemExit(f"{name} not found in the downloaded dataset at {path}")
        shutil.copy(src, os.path.join(RAW_DIR, name))
    return fake, true


def load_and_clean(fake_path, true_path):
    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)
    fake["label"] = 1  # FAKE
    true["label"] = 0  # REAL
    df = pd.concat([fake, true], ignore_index=True)
    n_raw = len(df)

    # 'subject' and 'date' are dropped on purpose: the subject values are completely
    # different for the two classes (data leakage), and dates are not content.
    df["input"] = [build_input(t, x) for t, x in zip(df["title"], df["text"])]
    df["n_words"] = df["input"].str.split().str.len()

    df = df[df["n_words"] >= 20]                      # drop empty / very short articles
    df = df.drop_duplicates(subset="input")           # exact duplicates
    df = df.drop_duplicates(subset="title", keep="first")  # re-posted articles
    print(f"raw rows: {n_raw:,} -> after cleaning & de-duplication: {len(df):,}")
    return df[["title", "input", "label", "n_words"]].reset_index(drop=True)


def make_splits(df, subset):
    if subset and subset < len(df):
        df, _ = train_test_split(df, train_size=subset, stratify=df["label"], random_state=SEED)
    train, temp = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp["label"], random_state=SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=6000,
                    help="number of articles to keep (stratified). 0 = all. Default 6000 so every notebook runs fast on Colab.")
    args = ap.parse_args()

    fake_path, true_path = get_raw_files()
    df = load_and_clean(fake_path, true_path)
    train, val, test = make_splits(df, args.subset)

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(os.path.join(OUT_DIR, f"{name}.csv"), index=False)
        print(f"{name:5s}: {len(part):6,} rows | fake ratio = {part['label'].mean():.3f}")
    print("Saved splits to", OUT_DIR)


if __name__ == "__main__":
    main()
