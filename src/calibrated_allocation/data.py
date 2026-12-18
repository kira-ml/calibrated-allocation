"""Market data download, universe construction, and feature panel builders."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from . import config as C
from .covariance import ledoit_wolf_linear, ledoit_wolf_nonlinear, rmt_clean

ASSET_FEATURES = [
    "mom_1m",
    "mom_3m",
    "mom_6m",
    "mom_12_1",
    "vol_12m",
    "downside_vol_6m",
    "beta_12m",
    "corr_market_6m",
    "max_ret_1m",
    "skew_6m",
    "log_dollar_volume_3m",
]

STATE_FEATURES = [
    "mkt_ret_1m",
    "mkt_ret_12m",
    "mkt_vol_21d",
    "xs_disp_21d",
    "avg_corr_63d",
    "eff_breadth",
    "avg_vol_12m",
]


def download_raw(force: bool = False) -> None:
    """Download adjusted prices and volume for candidates plus SPY and ^IRX."""
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    price_path = C.DATA_RAW / "prices.csv"
    vol_path = C.DATA_RAW / "volume.csv"
    rf_path = C.DATA_RAW / "rf_yield.csv"
    meta_path = C.DATA_RAW / "download_meta.json"
    if price_path.exists() and vol_path.exists() and rf_path.exists() and not force:
        return

    tickers = list(dict.fromkeys(C.CANDIDATES + ["SPY", "^IRX"]))
    frames_close, frames_vol, failed = {}, {}, {}
    for i, tick in enumerate(tickers):
        for attempt in range(3):
            try:
                df = yf.download(
                    tick,
                    start=C.DATA_START,
                    end=C.DATA_END,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
                if df is None or df.empty:
                    raise RuntimeError("empty download")
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                close = df["Close"].dropna()
                if len(close) < 1000:
                    raise RuntimeError(f"short history: {len(close)}")
                frames_close[tick] = close.rename(tick)
                if "Volume" in df.columns and tick != "^IRX":
                    frames_vol[tick] = df["Volume"].reindex(close.index).rename(tick)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    failed[tick] = str(exc)
                time.sleep(1.0)
        if (i + 1) % 20 == 0:
            print(f"downloaded {i + 1}/{len(tickers)}", flush=True)

    close = pd.concat(frames_close.values(), axis=1).sort_index()
    volume = pd.concat(frames_vol.values(), axis=1).sort_index()
    rf = frames_close["^IRX"].rename("yield_pct")
    close.drop(columns=["^IRX"], errors="ignore").to_csv(price_path)
    volume.to_csv(vol_path)
    rf.to_frame().to_csv(rf_path)
    meta = {
        "tickers_requested": tickers,
        "failed": failed,
        "start": str(close.index.min().date()),
        "end": str(close.index.max().date()),
        "download_date": pd.Timestamp.today().date().isoformat(),
        "n_price_tickers": int(close.shape[1]),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    prices = pd.read_csv(C.DATA_RAW / "prices.csv", index_col=0, parse_dates=True)
    volume = pd.read_csv(C.DATA_RAW / "volume.csv", index_col=0, parse_dates=True)
    rf = pd.read_csv(C.DATA_RAW / "rf_yield.csv", index_col=0, parse_dates=True)[
        "yield_pct"
    ]
    # Keep only columns with complete coverage from the first trading day of 2002.
    prices = prices.loc["2002-01-02":]
    common = [c for c in C.CANDIDATES if c in prices.columns]
    complete = [c for c in common if prices[c].notna().mean() > 0.995]
    prices = prices[complete].ffill()
    volume = volume.reindex(prices.index)[complete].ffill()
    rf = rf.reindex(prices.index).ffill()
    return prices, volume, rf


def select_universe(prices: pd.DataFrame, volume: pd.DataFrame) -> list[str]:
    dollar_vol = (prices * volume).loc[C.UNIVERSE_SELECT_START : C.UNIVERSE_SELECT_END]
    score = dollar_vol.median().sort_values(ascending=False)
    return sorted(score.head(C.UNIVERSE_SIZE).index.tolist())


def _safe_rolling_skew(x: pd.Series, window: int) -> pd.Series:
    return x.rolling(window, min_periods=window).skew()


def _rank_normalize_cross_section(arr: np.ndarray) -> np.ndarray:
    """Cross-sectional rank -> normal scores, clipped to +/-3, per column."""
    out = np.zeros_like(arr, dtype=float)
    from scipy.stats import norm

    N, F = arr.shape
    for j in range(F):
        col = arr[:, j]
        valid = np.isfinite(col)
        if valid.sum() < 3:
            continue
        ranks = pd.Series(col[valid]).rank(method="average").to_numpy()
        pct = (ranks - 0.5) / valid.sum()
        z = norm.ppf(np.clip(pct, 1e-4, 1 - 1e-4))
        out[valid, j] = np.clip(z, -3.0, 3.0)
    return out


def build_feature_arrays(
    prices: pd.DataFrame,
    volume: pd.DataFrame,
    rf: pd.Series,
    universe: list[str],
    rebalance_dates: pd.DatetimeIndex,
) -> dict:
    """Build point-in-time asset features and market state at each rebalance date.

    Every feature at date t uses daily observations dated <= t. Targets use the
    following month-end return and are never included in features or covariance.
    """
    P = prices[universe].astype(float)
    V = volume[universe].astype(float)
    R = P.pct_change().fillna(0.0)  # decimal daily returns
    mkt = R.mean(axis=1)
    dv = (P * V).replace(0.0, np.nan)

    # Daily rolling asset characteristics.
    f = {}
    f["mom_1m"] = P.pct_change(21)
    f["mom_3m"] = P.pct_change(63)
    f["mom_6m"] = P.pct_change(126)
    f["mom_12_1"] = P.shift(21) / P.shift(252) - 1.0
    f["vol_12m"] = R.rolling(252, min_periods=200).std() * np.sqrt(252)
    neg = R.where(R < 0, 0.0)
    f["downside_vol_6m"] = neg.rolling(126, min_periods=100).std() * np.sqrt(252)
    cov_mkt = R.rolling(252, min_periods=200).cov(mkt)
    var_mkt = mkt.rolling(252, min_periods=200).var()
    f["beta_12m"] = cov_mkt.div(var_mkt, axis=0)
    f["corr_market_6m"] = R.rolling(126, min_periods=100).corr(mkt)
    f["max_ret_1m"] = R.rolling(21, min_periods=15).max()
    f["skew_6m"] = R.apply(lambda s: _safe_rolling_skew(s, 126))
    f["log_dollar_volume_3m"] = np.log(dv.rolling(63, min_periods=40).median())

    # Map each month-end rebalance to the last trading day <= that date.
    idx = R.index
    day_pos = np.searchsorted(idx.values, rebalance_dates.values, side="right") - 1
    day_dates = idx[day_pos]

    X_list, state_list, target_list, ret_next_list, rf_list = [], [], [], [], []
    cov_lw, cov_nl, cov_rmt = [], [], []
    snapshot_dates = []
    monthly_hist = []

    monthly_price = P.resample("ME").last()
    monthly_return = monthly_price.pct_change() * 100.0  # percent
    monthly_dates = monthly_return.index

    for pos, t in zip(day_pos, day_dates):
        pos = int(pos)
        raw = np.column_stack(
            [f[name].loc[t].to_numpy(dtype=float) for name in ASSET_FEATURES]
        )
        X_list.append(_rank_normalize_cross_section(raw))

        # Market state features (all trailing).
        r_window = R.iloc[max(0, pos - 251) : pos + 1]
        m21 = mkt.iloc[max(0, pos - 20) : pos + 1]
        state_list.append(
            [
                float(mkt.iloc[max(0, pos - 20) : pos + 1].sum() * 100.0),
                float(mkt.iloc[max(0, pos - 251) : pos + 1].sum() * 100.0),
                float(m21.std() * np.sqrt(252) * 100.0),
                float((f["mom_1m"].loc[t]).std() * 100.0),
                float(
                    np.clip(
                        r_window.iloc[-63:]
                        .corr()
                        .to_numpy()[np.triu_indices(len(universe), 1)]
                        .mean(),
                        -0.9,
                        0.99,
                    )
                ),
                float(
                    len(universe)
                    / (
                        1.0
                        + (len(universe) - 1.0)
                        * max(
                            0.0,
                            float(
                                np.clip(
                                    r_window.iloc[-63:]
                                    .corr()
                                    .to_numpy()[np.triu_indices(len(universe), 1)]
                                    .mean(),
                                    -0.9,
                                    0.99,
                                )
                            ),
                        )
                    )
                ),
                float(f["vol_12m"].loc[t].mean()),
            ]
        )

        # Next-month return: month-end t -> next month-end.
        rebal_month = pd.Timestamp(t).to_period("M").to_timestamp("M")
        loc = monthly_dates.get_loc(rebal_month)
        if loc + 1 >= len(monthly_dates):
            raise ValueError("no next-month return available")
        next_ret = monthly_return.iloc[loc + 1][universe].to_numpy(dtype=float)
        ret_next_list.append(next_ret)
        target_list.append(next_ret - next_ret.mean())

        # Risk-free annualized yield observed at t (percent); monthly percent.
        y = float(rf.loc[t])
        rf_list.append(((1.0 + y / 100.0) ** (1.0 / 12.0) - 1.0) * 100.0)
        snapshot_dates.append(rebal_month)
        hist_start = max(0, loc - 35)
        monthly_hist.append(
            monthly_return.iloc[hist_start : loc + 1][universe].to_numpy(dtype=float)
        )

        # Covariance from trailing 252 trading days ending at t.
        rw = R.iloc[max(0, pos - 251) : pos + 1]
        rw = rw.iloc[-252:]
        cov_lw.append(ledoit_wolf_linear(rw.to_numpy()))
        cov_nl.append(ledoit_wolf_nonlinear(rw.to_numpy()))
        cov_rmt.append(rmt_clean(rw.to_numpy()))

    state = np.asarray(state_list, dtype=float)
    return {
        "dates": pd.DatetimeIndex(snapshot_dates),
        "X": np.asarray(X_list, dtype=float),
        "state": state,
        "target": np.asarray(target_list, dtype=float),
        "ret_next": np.asarray(ret_next_list, dtype=float),
        "rf_next": np.asarray(rf_list, dtype=float),
        "cov_lw": np.asarray(cov_lw, dtype=float),
        "cov_nl": np.asarray(cov_nl, dtype=float),
        "cov_rmt": np.asarray(cov_rmt, dtype=float),
        "monthly_hist": np.asarray(monthly_hist, dtype=float),
        "universe": universe,
    }


def compute_adv_usd(
    prices: pd.DataFrame, volume: pd.DataFrame, dates, universe: list[str]
) -> np.ndarray:
    """Trailing 63-trading-day median dollar volume (point-in-time).

    For each rebalance date t, the window ends at the last trading day <= t.
    Dollar volume uses the same adjusted prices and reported volume as the feature
    panel; it is a liquidity proxy, not exchange consolidated tape ADV.
    """
    P = prices[universe].astype(float)
    V = volume[universe].astype(float)
    dv = (P * V).replace(0.0, np.nan)
    idx = prices.index
    rows: list[np.ndarray] = []
    for t in pd.DatetimeIndex(dates):
        pos = int(idx.searchsorted(pd.Timestamp(t), side="right") - 1)
        if pos < 0:
            raise ValueError(f"rebalance date {t} precedes price history")
        row = dv.iloc[max(0, pos - 62) : pos + 1].median().to_numpy(dtype=float)
        if not np.isfinite(row).all() or (row <= 0).any():
            raise ValueError(f"non-finite or non-positive ADV at {t}")
        rows.append(row)
    return np.asarray(rows, dtype=float)


def build_adv_table(force: bool = False) -> dict:
    """Build and cache the liquidity/ADV table aligned to the frozen panel."""
    processed = C.DATA_PROCESSED
    path = processed / "adv_usd.npz"
    panel = load_dataset()
    if path.exists() and not force:
        return load_adv_usd(panel)
    prices, volume, _ = load_raw()
    adv = compute_adv_usd(prices, volume, panel["dates"], panel["universe"])
    np.savez_compressed(
        path,
        dates=np.asarray(pd.DatetimeIndex(panel["dates"])),
        universe=np.asarray(panel["universe"]),
        adv_usd=adv,
    )
    return load_adv_usd(panel)


def load_adv_usd(panel: dict | None = None) -> np.ndarray:
    """Load and validate the cached ADV table against the frozen panel."""
    panel = load_dataset() if panel is None else panel
    path = C.DATA_PROCESSED / "adv_usd.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; rebuild it with calibrated_allocation.data.build_adv_table()"
        )
    z = np.load(path, allow_pickle=True)
    dates = pd.DatetimeIndex(z["dates"])
    universe = [str(x) for x in z["universe"].tolist()]
    adv = np.asarray(z["adv_usd"], dtype=float)
    if not dates.equals(pd.DatetimeIndex(panel["dates"])):
        raise ValueError("adv_usd dates do not match frozen panel dates")
    if universe != list(panel["universe"]):
        raise ValueError("adv_usd universe does not match frozen panel universe")
    if adv.shape != (len(dates), len(universe)):
        raise ValueError("adv_usd has unexpected shape")
    if not np.isfinite(adv).all() or (adv <= 0).any():
        raise ValueError("adv_usd must be finite and strictly positive")
    return adv


def build_dataset(force_download: bool = False) -> dict:
    """Build and cache the complete point-in-time panel."""
    download_raw(force=force_download)
    prices, volume, rf = load_raw()
    universe = select_universe(prices, volume)

    # Rebalance months with a next-month return available.
    monthly_dates = prices.resample("ME").last().index
    all_rebal = monthly_dates[
        (monthly_dates >= "2005-01-31") & (monthly_dates <= C.TEST_END)
    ]
    # Include a two-month warm-up before test start via full panel; start 2005-01.
    data = build_feature_arrays(prices, volume, rf, universe, all_rebal)

    # Fit state standardization on training dates only.
    train_mask = (data["dates"] >= C.TRAIN_START) & (data["dates"] <= C.TRAIN_END)
    mean = data["state"][train_mask].mean(axis=0)
    std = data["state"][train_mask].std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    data["state_mean"] = mean
    data["state_std"] = std
    data["state_z"] = (data["state"] - mean) / std

    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        C.DATA_PROCESSED / "panel.npz",
        **{k: v for k, v in data.items() if k != "universe"},
    )
    pd.DataFrame({"ticker": universe}).to_csv(
        C.DATA_PROCESSED / "universe.csv", index=False
    )
    meta = {
        "universe": universe,
        "n_assets": len(universe),
        "n_months": int(len(data["dates"])),
        "first_rebalance": str(data["dates"].min().date()),
        "last_rebalance": str(data["dates"].max().date()),
        "asset_features": ASSET_FEATURES,
        "state_features": STATE_FEATURES,
        "selection_rule": "complete history 2002-2026 and top-50 median dollar volume 2003-2004; survivorship-biased by construction",
    }
    (C.DATA_PROCESSED / "panel_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    build_adv_table(force=True)
    return data


def load_dataset() -> dict:
    path = C.DATA_PROCESSED / "panel.npz"
    if not path.exists():
        return build_dataset()
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    d["dates"] = pd.DatetimeIndex(d["dates"])
    d["universe"] = pd.read_csv(C.DATA_PROCESSED / "universe.csv")["ticker"].tolist()
    return d


def split_indices(dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    dates = pd.DatetimeIndex(dates)
    train = np.where((dates >= C.TRAIN_START) & (dates <= C.TRAIN_END))[0]
    calib = np.where((dates >= C.CALIB_START) & (dates <= C.CALIB_END))[0]
    test = np.where((dates >= C.TEST_START) & (dates <= C.TEST_END))[0]
    return {"train": train, "calib": calib, "test": test}
