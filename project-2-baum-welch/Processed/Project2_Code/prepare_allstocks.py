"""Prepare Kaggle 'S&P 500 stock data' (all_stocks_5yr.csv) for Baum-Welch.

One observation sequence per stock: daily log return of `close`, discretized
into 5 symbols. No hidden labels exist; only observations are produced.

Run (from Project2_Code):  python prepare_allstocks.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "Raw" / "all_stocks_5yr.csv"
OUT = ROOT / "data" / "processed_kaggle"
SYMBOLS = ["Big Down", "Down", "Flat", "Up", "Big Up"]
QUANTILES = [0.10, 0.35, 0.65, 0.90]
TEST_DAYS = 252  # last ~1 trading year held out for R8


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(RAW, parse_dates=["date"])

    # 1) one column: close price, one column per stock, rows = dates
    close = d.pivot(index="date", columns="Name", values="close").sort_index()

    # 2) keep only stocks with the full history (same length => clean 2-D array)
    full = close.dropna(axis=1)
    dropped = close.shape[1] - full.shape[1]

    # 3) daily log return
    ret = np.log(full).diff().dropna()
    train_ret, test_ret = ret.iloc[:-TEST_DAYS], ret.iloc[-TEST_DAYS:]

    # 4) bin edges from pooled TRAIN returns only (no leakage)
    edges = np.quantile(train_ret.to_numpy().ravel(), QUANTILES)
    enc = lambda x: np.digitize(x, edges).astype(np.int8)

    train_obs = enc(train_ret.to_numpy().T)   # shape (n_stocks, n_train_days)
    test_obs = enc(test_ret.to_numpy().T)     # shape (n_stocks, 252)

    # extra: equal-weight 'market' sequence (smoother, regimes are clearer)
    mkt = ret.mean(axis=1)
    mkt_edges = np.quantile(mkt.iloc[:-TEST_DAYS], QUANTILES)
    mkt_obs = np.digitize(mkt.to_numpy(), mkt_edges).astype(np.int8)

    np.save(OUT / "train_sequences.npy", train_obs)
    np.save(OUT / "test_sequences.npy", test_obs)
    np.save(OUT / "market_sequence.npy", mkt_obs)
    pd.Series(full.columns).to_csv(OUT / "tickers.csv", index=False, header=["ticker"])
    pd.DataFrame({"date": mkt.index, "market_return": mkt.values,
                  "obs": mkt_obs}).to_csv(OUT / "market_observations.csv", index=False)

    meta = dict(source="Kaggle camnugent/sandp500 (all_stocks_5yr.csv)",
                period=[str(ret.index[0].date()), str(ret.index[-1].date())],
                observation="daily log return of close", symbols=SYMBOLS,
                bin_edges=[float(e) for e in edges], n_stocks_used=int(full.shape[1]),
                n_stocks_dropped_incomplete=int(dropped),
                train_shape=list(train_obs.shape), test_shape=list(test_obs.shape),
                market_len=int(len(mkt_obs)), suggested_N=3)
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2))

    print("stocks used/dropped:", full.shape[1], dropped)
    print("train", train_obs.shape, "test", test_obs.shape, "market", mkt_obs.shape)
    print("edges", np.round(edges, 5))
    print("train freq", dict(zip(SYMBOLS, np.round(np.bincount(train_obs.ravel()) / train_obs.size, 3))))
    print("market freq", dict(zip(SYMBOLS, np.round(np.bincount(mkt_obs) / len(mkt_obs), 3))))


if __name__ == "__main__":
    main()
