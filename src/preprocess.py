"""Stage 2 - PREPROCESS: validate the raw data, build the label, split train/val/test.

Reads data/raw.csv and writes data/train.csv, data/val.csv, data/test.csv (each with a
`label` column: 1 = phishing, 0 = legitimate). Run from the project root.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from params import load_params


def main():
    params = load_params()
    cfg, seed = params["preprocess"], params["seed"]

    raw = pd.read_csv("data/raw.csv")

    # Basic data-quality checks: fail early, before any training happens
    assert not raw.isna().any().any(), "raw data contains missing values"
    assert raw["Result"].isin([-1, 1]).all(), "unexpected values in the Result column"

    y = (raw.pop("Result") == cfg["positive_label"]).astype(int)   # 1 = phishing
    X = raw
    print(f"Rows: {len(X)}, features: {X.shape[1]}, phishing share: {y.mean():.1%}")

    # Stratified so every split keeps the same phishing share
    holdout = cfg["val_size"] + cfg["test_size"]
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=holdout, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=cfg["test_size"] / holdout, stratify=y_tmp, random_state=seed)

    for name, Xs, ys in [("train", X_train, y_train), ("val", X_val, y_val),
                         ("test", X_test, y_test)]:
        Xs.assign(label=ys).to_csv(f"data/{name}.csv", index=False)
        print(f"  data/{name}.csv: {len(Xs)} rows, phishing share {ys.mean():.1%}")


if __name__ == "__main__":
    main()
