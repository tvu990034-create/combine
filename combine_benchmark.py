from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COST_BPS = 2.0
N_FOLDS = 4
SEED = 20261205
REVERSE_COLS = [
    "reverse_volume_z20", "reverse_bb_z20", "reverse_od_vol_normal_price",
    "reverse_od_vol_normal_price_score", "reverse_vol_surge_3sigma",
    "reverse_three_down_volume", "reverse_trend_chop",
]


def load_bars(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for c in required - {"timestamp"}:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=list(required)).sort_values("timestamp")
    df = df.drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid OHLCV rows")
    return df


def make_dataset(bars: pd.DataFrame):
    """Features available at close(t); label is open(t+1) to close(t+1)."""
    o, h, l, c, v = (bars[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    ret = c.pct_change()
    X = pd.DataFrame(index=bars.index)
    for lag in (0, 1, 2, 3, 6, 12, 24):
        X[f"ret_{lag}"] = ret.shift(lag) if lag else ret
    X["body"] = (c - o) / o
    X["range"] = (h - l) / c.replace(0, np.nan)
    X["upper_wick"] = (h - np.maximum(o, c)) / c
    X["lower_wick"] = (np.minimum(o, c) - l) / c
    X["close_location"] = (c - l) / (h - l).replace(0, np.nan)
    X["gap_from_prev"] = o / c.shift(1) - 1.0
    for w in (3, 6, 12, 20, 24, 48):
        X[f"volatility_{w}"] = ret.rolling(w, min_periods=w).std()
        X[f"momentum_{w}"] = c / c.shift(w) - 1.0
        X[f"volume_z_{w}"] = (v - v.rolling(w, min_periods=w).mean()) / v.rolling(w, min_periods=w).std()

    # Match REVERSE's selected OD_vol_normal_price candidate:
    # volume_z_20 > 2 and |Bollinger z_20| < 1, score = event * sign(ret_1).
    bb_mid = c.rolling(20, min_periods=20).mean()
    bb_std = c.rolling(20, min_periods=20).std()
    bb_z20 = (c - bb_mid) / (bb_std + 1e-12)
    vol_z20 = X["volume_z_20"]
    reverse_event = ((vol_z20 > 2.0) & (bb_z20.abs() < 1.0)).astype(float)
    X["reverse_volume_z20"] = vol_z20
    X["reverse_bb_z20"] = bb_z20
    X["reverse_od_vol_normal_price"] = reverse_event
    X["reverse_od_vol_normal_price_score"] = reverse_event * np.sign(ret)
    X["reverse_vol_surge_3sigma"] = (vol_z20 > 3.0).astype(float) * np.sign(ret)
    X["reverse_three_down_volume"] = (
        (ret < 0) & (ret.shift(1) < 0) & (ret.shift(2) < 0) & (vol_z20 > 1.0)
    ).astype(float)
    X["reverse_trend_chop"] = (
        X["momentum_6"].abs() < X["volatility_6"] * 1.5
    ).astype(float)

    next_open, next_close = o.shift(-1), c.shift(-1)
    next_return = (next_close - next_open) / next_open
    contiguous = bars["timestamp"].shift(-1).sub(bars["timestamp"]).dt.total_seconds().eq(300)
    valid = contiguous & next_return.notna() & X.notna().all(axis=1)
    X = X.loc[valid].replace([np.inf, -np.inf], np.nan)
    finite = np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
    X = X.iloc[np.flatnonzero(finite)].astype(float).reset_index(drop=True)
    returns = next_return.loc[valid].to_numpy(dtype=float)[finite]
    labels = (returns > 0).astype(int)
    timestamps = bars.loc[valid, "timestamp"].reset_index(drop=True).iloc[np.flatnonzero(finite)].reset_index(drop=True)
    events = X["reverse_od_vol_normal_price"].to_numpy(dtype=bool)
    return X, labels, returns, timestamps, events


def make_model(kind: str, seed: int):
    if kind == "logistic":
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=0.1, max_iter=600, class_weight="balanced", random_state=seed)
        )
    if kind == "forest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=180, min_samples_leaf=30, max_features=0.7,
                class_weight="balanced_subsample", n_jobs=-1, random_state=seed
            )
        )
    if kind == "hgb":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(
                max_iter=120, max_leaf_nodes=7, learning_rate=0.04,
                l2_regularization=5.0, random_state=seed
            )
        )
    raise ValueError(kind)


def direction(probability: np.ndarray) -> np.ndarray:
    return np.where(probability >= 0.5, 1, -1)


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = wins / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n))) / den
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def score_metrics(name: str, pred: np.ndarray, returns: np.ndarray,
                  selected: np.ndarray, denominator: int, timestamps: pd.Series,
                  latency_ms: float = 0.0) -> dict:
    selected = np.asarray(selected, dtype=bool)
    idx = np.flatnonzero(selected)
    n = len(idx)
    if n == 0:
        return {
            "workflow": name, "signals": 0, "coverage": 0.0, "accuracy": None,
            "net_win_rate": None, "wilson_95": [None, None], "profit_factor": None,
            "expectancy_bps": None, "trades_per_trading_year": 0.0,
            "inference_ms_per_prediction": latency_ms,
        }
    gross = pred[idx] * returns[idx] * 10000.0
    net = gross - COST_BPS
    wins = net > 0
    gains = float(net[net > 0].sum())
    losses = float(-net[net < 0].sum())
    lo, hi = wilson_interval(int(wins.sum()), n)
    actual = np.where(returns[idx] > 0, 1, -1)
    # Annualize using observed distinct trading days in the evaluated timestamps.
    trading_days = max(1, timestamps.iloc[idx].dt.normalize().nunique())
    trades_per_year = n / trading_days * 252.0
    equity = np.cumprod(1.0 + np.where(selected, (pred * returns * 10000.0 - COST_BPS) / 10000.0, 0.0))
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdown = equity / np.maximum(peaks, 1e-12) - 1.0
    return {
        "workflow": name, "signals": n, "coverage": float(n / max(1, denominator)),
        "accuracy": float(np.mean(pred[idx] == actual)),
        "net_win_rate": float(wins.mean()), "wilson_95": [lo, hi],
        "profit_factor": float(gains / losses) if losses > 0 else None,
        "expectancy_bps": float(net.mean()),
        "trades_per_trading_year": float(trades_per_year),
        "max_drawdown": float(drawdown.min()),
        "inference_ms_per_prediction": float(latency_ms),
    }


def run(data_path: Path, output: Path) -> dict:
    bars = load_bars(data_path)
    X, y, returns, timestamps, reverse_events = make_dataset(bars)
    n = len(X)
    if n < 5000:
        raise ValueError(f"Only {n} usable samples; expected at least 5000.")

    warm = int(n * 0.40)
    edges = np.linspace(warm, n, N_FOLDS + 1, dtype=int)
    base_cols = [c for c in X.columns if c not in REVERSE_COLS]
    model_specs = {
        "baseline_logistic": ("logistic", base_cols),
        "baseline_forest": ("forest", base_cols),
        "baseline_hgb": ("hgb", base_cols),
        "reverse_soft_logistic": ("logistic", list(X.columns)),
        "reverse_soft_hgb": ("hgb", list(X.columns)),
    }
    probs = {name: np.full(n, np.nan) for name in model_specs}
    latency = {name: 0.0 for name in model_specs}
    fold_ranges = []

    # Every test block is strictly later than its training data; one adjacent
    # sample is purged because its label would overlap the first test candle.
    for fold in range(N_FOLDS):
        start, end = int(edges[fold]), int(edges[fold + 1])
        train_end = start - 1
        fold_ranges.append((start, end))
        if train_end < 1500:
            continue
        for name, (kind, cols) in model_specs.items():
            model = make_model(kind, SEED + fold)
            model.fit(X.iloc[:train_end][cols], y[:train_end])
            t0 = time.perf_counter()
            probs[name][start:end] = model.predict_proba(X.iloc[start:end][cols])[:, 1]
            batch_elapsed = (time.perf_counter() - t0) * 1000
            # Estimate single-observation inference latency after the batch fit.
            one = X.iloc[end - 1:end][cols]
            t1 = time.perf_counter()
            for _ in range(20):
                model.predict_proba(one)
            latency[name] = (time.perf_counter() - t1) * 1000 / 20.0

    evaluation = np.zeros(n, dtype=bool)
    evaluation[warm:] = True
    base_prob = probs["baseline_hgb"]
    base_dir = direction(np.nan_to_num(base_prob, nan=0.5))
    finite_base = evaluation & np.isfinite(base_prob)

    # OOF failure detectors. They are not trained on in-sample fitted values:
    # each training row is a prediction from an earlier chronological OOS fold.
    failure_prob = {kind: np.full(n, np.nan) for kind in ("logistic", "forest", "hgb")}
    for fold, (start, end) in enumerate(fold_ranges):
        prior = finite_base & (np.arange(n) < start)
        if int(prior.sum()) < 500:
            continue
        prior_dir = direction(base_prob[prior])
        failure_y = (prior_dir * returns[prior] * 10000.0 <= COST_BPS).astype(int)
        if np.unique(failure_y).size < 2:
            continue
        prior_x = X.loc[prior, REVERSE_COLS].copy()
        prior_x["base_probability"] = base_prob[prior]
        prior_x["base_margin"] = np.abs(base_prob[prior] - 0.5)
        test_x = X.iloc[start:end][REVERSE_COLS].copy()
        test_x["base_probability"] = base_prob[start:end]
        test_x["base_margin"] = np.abs(base_prob[start:end] - 0.5)
        ok = np.isfinite(test_x["base_probability"].to_numpy())
        for kind in failure_prob:
            detector = make_model(kind, SEED + 100 + fold)
            detector.fit(prior_x, failure_y)
            if ok.any():
                failure_prob[kind][start:end][ok] = detector.predict_proba(test_x.loc[ok])[:, 1]

    denom = int(evaluation.sum())
    rows = []
    fold_rows = []
    # Direct base and soft-feature workflows.
    for name, p in probs.items():
        ok = evaluation & np.isfinite(p)
        rows.append(score_metrics(name, direction(np.nan_to_num(p, nan=0.5)), returns,
                                  ok, denom, timestamps, latency[name]))
        for fold, (start, end) in enumerate(fold_ranges, start=1):
            mask = np.zeros(n, dtype=bool)
            mask[start:end] = np.isfinite(p[start:end])
            fold_rows.append(score_metrics(f"{name}_fold_{fold}",
                                           direction(np.nan_to_num(p, nan=0.5)), returns,
                                           mask, int(mask.sum()), timestamps, latency[name]))

    # Exact selected REVERSE anomaly rule: event-only signal, its inversion,
    # and exclusion of the event while retaining the VNINDEX-style direction.
    event_eligible = finite_base & reverse_events
    reverse_score = X["reverse_od_vol_normal_price_score"].to_numpy()
    reverse_pred = -np.sign(reverse_score)
    reverse_pred[reverse_pred == 0] = 1
    rows.append(score_metrics("reverse_selected_rule_inverted_event_only",
                              reverse_pred, returns, event_eligible, denom,
                              timestamps, 0.0))
    rows.append(score_metrics("reverse_hard_filter_exclude_event",
                              base_dir, returns, finite_base & ~reverse_events,
                              denom, timestamps, latency["baseline_hgb"]))
    # Use the reverse rule as a directional correction only on its flagged events.
    event_corrected = base_dir.copy()
    event_corrected[reverse_events] = reverse_pred[reverse_events]
    rows.append(score_metrics("reverse_event_conditional_inversion",
                              event_corrected, returns, finite_base, denom,
                              timestamps, latency["baseline_hgb"]))

    # Compare failure filters and full-coverage conditional inversion.
    for kind, fp in failure_prob.items():
        meta_ok = evaluation & np.isfinite(fp) & np.isfinite(base_prob)
        if not meta_ok.any():
            continue
        meta_x_den = int(meta_ok.sum())
        rows.append(score_metrics(f"baseline_hgb_matched_{kind}_meta_sample",
                                  base_dir, returns, meta_ok, meta_x_den,
                                  timestamps, latency["baseline_hgb"]))
        for threshold in (0.40, 0.50, 0.60, 0.70):
            accepted = meta_ok & (fp < threshold)
            rows.append(score_metrics(f"failure_filter_{kind}_p{threshold:.2f}",
                                      base_dir, returns, accepted, meta_x_den,
                                      timestamps, latency["baseline_hgb"]))
            # Genuine conditional policy: preserve the baseline direction when
            # failure risk is low and invert it when risk is high, on every row.
            conditional = base_dir.copy()
            conditional[fp >= threshold] *= -1
            rows.append(score_metrics(f"conditional_inversion_{kind}_p{threshold:.2f}",
                                      conditional, returns, meta_ok, meta_x_den,
                                      timestamps, latency["baseline_hgb"]))
            # Diagnostic only: trade just the inverted high-risk subset.
            rows.append(score_metrics(f"invert_highrisk_only_{kind}_p{threshold:.2f}",
                                      -base_dir, returns, meta_ok & (fp >= threshold),
                                      meta_x_den, timestamps, latency["baseline_hgb"]))

    # Summarize fold stability of the primary model and best meta policies.
    for fold, (start, end) in enumerate(fold_ranges, start=1):
        mask = np.zeros(n, dtype=bool)
        mask[start:end] = np.isfinite(base_prob[start:end])
        fold_rows.append(score_metrics(f"baseline_hgb_fold_{fold}", base_dir,
                                       returns, mask, int(mask.sum()), timestamps,
                                       latency["baseline_hgb"]))

    end_date = timestamps.iloc[-1]
    start_date = timestamps.iloc[0]
    results = {
        "instrument": "VN30F1M",
        "bar_interval_minutes": 5,
        "decision_timing": "after each completed 5-minute bar",
        "prediction_target": "next contiguous 5-minute bar open-to-close direction",
        "entry_exit": "next bar open to next bar close",
        "cost_bps_round_trip": COST_BPS,
        "usable_samples": int(n),
        "evaluation_samples": denom,
        "oos_start": str(timestamps.iloc[warm]),
        "oos_end": str(end_date),
        "folds": N_FOLDS,
        "coverage_denominator": "all eligible OOS next-contiguous-bar decisions",
        "cold_start_note": "The failure detector abstains from making meta predictions until it has at least 500 prior OOS base-model predictions.",
        "latency_note": "single-row in-process model inference estimate; excludes feed, bar-finalization, network, and broker latency",
        "workflows": rows,
        "fold_results": fold_rows,
        "limitations": [
            "This is a common-data proxy benchmark, not a full execution of both source repositories' autonomous candidate-selection pipelines.",
            "REVERSE OD_vol_normal_price rule is reproduced from its source equation; other reverse candidate families are not yet imported.",
            "The VNINDEX production optimizer's saved candidate is not exactly reproduced; baseline model families approximate its causal OHLCV classification task.",
            "The final historical segment is included as chronological OOS folds; hyperparameter exploration on these results consumes it.",
            "Accuracy and net win rate differ because the latter deducts 2 bps round-trip costs.",
            "Historical OHLCV candle fills are not executable bid/ask fills."
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "benchmark.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(rows).to_csv(output / "benchmark.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(output / "fold_results.csv", index=False)
    pd.DataFrame({
        "timestamp": timestamps,
        "actual_next_open_close_return": returns,
        **{f"probability_up_{k}": v for k, v in probs.items()},
        **{f"failure_probability_{k}": v for k, v in failure_prob.items()},
        "reverse_event": reverse_events.astype(int),
    }).to_csv(output / "predictions.csv", index=False)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    result = run(args.data, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
