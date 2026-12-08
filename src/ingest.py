"""Stage 1 - INGEST: download the raw phishing dataset from OpenML into data/raw.csv.

Run from the project root. Output is the untouched source data (features + the original
`Result` column), so every later stage starts from the same versioned snapshot.
"""
import os

from sklearn.datasets import fetch_openml

from params import load_params


def main():
    cfg = load_params()["ingest"]
    ds = fetch_openml(data_id=cfg["openml_id"], as_frame=True)

    df = ds.data.apply(lambda col: col.astype(str).astype(int))   # categories -> integers
    df["Result"] = ds.target.astype(str).astype(int)              # original label, -1 or 1

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/raw.csv", index=False)
    print(f"Ingested {len(df)} rows x {df.shape[1] - 1} features -> data/raw.csv")


if __name__ == "__main__":
    main()
