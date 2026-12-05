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
FOLDS = 4
SEED = 20261205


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
    return df


def make_dataset(bars: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """Features at t; label is next contiguous bar's open-to-close return."""
    o, h, l, c, v = (bars[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    ret = c.pct_change()
    features = pd.DataFrame(index=bars.index)
    for lag in (0, 1, 2, 3, 6, 12, 24):
        features[f"ret_{lag}"] = ret.shift(lag) if lag else ret
    features["body"] = (c - o) / o
    features["range"] = (h - l) / c.replace(0, np.nan)
    features["upper_wick"] = (h - np.maximum(o, c)) / c
    features["lower_wick"] = (np.minimum(o, c) - l) / c
    features["close_location"] = (c - l) / (h - l).replace(0, np.nan)
    features["gap_from_prev"] = o / c.shift(1) - 1
    for w in (3, 6, 12, 24, 48):
        features[f"volatility_{w}"] = ret.rolling(w).std()
        features[f"momentum_{w}"] = c / c.shift(w) - 1
        features[f"volume_z_{w}"] = (v - v.rolling(w).mean()) / v.rolling(w).std()
    # REVERSE-style failure/anomaly descriptors, strictly contemporaneous/lagged.
    features["volume_spike"] = features["volume_z_24"]
    features["normal_price_volume_spike"] = (
        (features["volume_z_24"] > 1.5) & (features["range"].abs() < features["range"].rolling(48).median())
    ).astype(float)
    features["three_down_then_volume"] = (
        (ret.shift(0) < 0) & (ret.shift(1) < 0) & (ret.shift(2) < 0)
        & (features["volume_z_24"] > 1.0)
    ).astype(float)
    features["trend_chop"] = (features["momentum_6"].abs() < features["volatility_6"] * 1.5).astype(float)

    next_open = o.shift(-1)
    next_close = c.shift(-1)
    target_return = (next_close - next_open) / next_open
    contiguous = bars["timestamp"].shift(-1).sub(bars["timestamp"]).dt.total_seconds().eq(300)
    valid = contiguous & target_return.notna() & features.notna().all(axis=1)
    features = features.loc[valid].replace([np.inf, -np.inf], np.nan)
    target_return = target_return.loc[valid].to_numpy(dtype=float)
    labels = (target_return > 0).astype(int)
    meta = bars.loc[valid, ["timestamp"]].reset_index(drop=True)
    return features.reset_index(drop=True), labels, target_return, meta


def make_model(kind: str, seed: int = SEED):
    if kind == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, max_iter=500, class_weight="balanced"))
    if kind == "forest":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=250, min_samples_leaf=30,
                                                    max_features=0.7, class_weight="balanced_subsample",
                                                    n_jobs=-1, random_state=seed))
    return make_pipeline(SimpleImputer(strategy="median"),
                         HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=7,
                                                         learning_rate=0.04, l2_regularization=5.0,
                                                         random_state=seed))


def directional_score(prob: np.ndarray) -> np.ndarray:
    return np.where(prob >= 0.5, 1, -1)


def metrics(name: str, direction: np.ndarray, returns: np.ndarray, eligible: np.ndarray,
            latency_ms: float) -> dict:
    idx = np.flatnonzero(eligible)
    if len(idx) == 0:
        return {"workflow": name, "trades": 0, "coverage": 0.0, "accuracy": None,
                "net_win_rate": None, "profit_factor": None, "expectancy_bps": None,
                "inference_latency_ms": latency_ms}
    gross = direction[idx] * returns[idx] * 10000.0
    net = gross - COST_BPS
    wins = net > 0
    gains, losses = net[net > 0].sum(), -net[net < 0].sum()
    return {
        "workflow": name, "trades": int(len(idx)), "coverage": float(len(idx) / len(returns)),
        "accuracy": float(np.mean(direction[idx] == np.where(returns[idx] > 0, 1, -1))),
        "net_win_rate": float(np.mean(wins)),
        "profit_factor": float(gains / losses) if losses > 0 else None,
        "expectancy_bps": float(np.mean(net)),
        "inference_latency_ms": float(latency_ms),
    }


def run(data_path: Path, output: Path) -> dict:
    bars = load_bars(data_path)
    X, y, returns, meta = make_dataset(bars)
    n = len(X)
    if n < 5000:
        raise ValueError(f"Only {n} usable contiguous samples; expected at least 5000.")
    # Four expanding-window test blocks. A small initial warm-up is reserved.
    warm = int(n * 0.40)
    edges = np.linspace(warm, n, FOLDS + 1, dtype=int)
    predictions = {k: np.full(n, np.nan) for k in ("base_logistic", "base_forest", "base_hgb", "soft_reverse")}
    # Out-of-fold base predictions, available only after each model's training window.
    for fold in range(FOLDS):
        start, end = edges[fold], edges[fold + 1]
        train_end = start - 1  # purge adjacent label overlap
        if train_end < 1000:
            continue
        base_cols = [c for c in X.columns if c not in {
            "volume_spike", "normal_price_volume_spike", "three_down_then_volume", "trend_chop"
        }]
        for key, kind, cols in (
            ("base_logistic", "logistic", base_cols),
            ("base_forest", "forest", base_cols),
            ("base_hgb", "hgb", base_cols),
            ("soft_reverse", "hgb", list(X.columns)),
        ):
            model = make_model(kind, SEED + fold)
            t0 = time.perf_counter()
            model.fit(X.iloc[:train_end][cols], y[:train_end])
            fit_seconds = time.perf_counter() - t0
            t1 = time.perf_counter()
            predictions[key][start:end] = model.predict_proba(X.iloc[start:end][cols])[:, 1]
            batch_ms = (time.perf_counter() - t1) * 1000 / max(1, end - start)
            predictions[key + "_latency"] = batch_ms

    eval_mask = np.zeros(n, dtype=bool)
    eval_mask[edges[0]:] = True
    valid_oof = eval_mask & np.isfinite(predictions["base_hgb"])
    reverse_cols = ["volume_spike", "normal_price_volume_spike", "three_down_then_volume",
                    "trend_chop", "volatility_6", "volatility_24"]
    # Train failure detector only on earlier OOF predictions; evaluate in the next chronological block.
    failure_prob = np.full(n, np.nan)
    for fold in range(FOLDS):
        start, end = edges[fold], edges[fold + 1]
        prior = valid_oof & (np.arange(n) < start)
        if prior.sum() < 500:
            continue
        base_dir_prior = directional_score(predictions["base_hgb"][prior])
        # A base decision is a failure when it does not clear the same round-trip cost.
        failure_y = (base_dir_prior * returns[prior] * 10000.0 <= COST_BPS).astype(int)
        meta_x_prior = X.loc[prior, reverse_cols].copy()
        meta_x_prior["base_probability"] = predictions["base_hgb"][prior]
        meta_x_prior["base_margin"] = np.abs(predictions["base_hgb"][prior] - 0.5)
        meta_x_test = X.iloc[start:end][reverse_cols].copy()
        meta_x_test["base_probability"] = predictions["base_hgb"][start:end]
        meta_x_test["base_margin"] = np.abs(predictions["base_hgb"][start:end] - 0.5)
        ok = np.isfinite(meta_x_test["base_probability"].to_numpy())
        if failure_y.min() == failure_y.max():
            continue
        detector = make_model("logistic", SEED + 100 + fold)
        detector.fit(meta_x_prior, failure_y)
        p = np.full(end - start, np.nan)
        if ok.any():
            p[ok] = detector.predict_proba(meta_x_test.loc[ok])[:, 1]
        failure_prob[start:end] = p

    rows = []
    base_dir = directional_score(np.nan_to_num(predictions["base_hgb"], nan=0.5))
    for key in ("base_logistic", "base_forest", "base_hgb", "soft_reverse"):
        p = predictions[key]
        eligible = eval_mask & np.isfinite(p)
        d = directional_score(np.nan_to_num(p, nan=0.5))
        rows.append(metrics(key, d, returns, eligible, predictions.get(key + "_latency", 0.0)))

    # Hard filter is predeclared: suppress extreme normal-price volume spikes.
    hard_eligible = eval_mask & np.isfinite(predictions["base_hgb"]) & (X["normal_price_volume_spike"].to_numpy() < 1)
    rows.append(metrics("reverse_hard_filter", base_dir, returns, hard_eligible,
                        predictions.get("base_hgb_latency", 0.0)))
    # Meta filter: thresholds are fixed ex ante, not optimized on test labels.
    meta_ok = eval_mask & np.isfinite(failure_prob)
    # Matched-sample baselines compare policies on identical timestamps.
    rows.append(metrics("base_hgb_matched_meta_sample", base_dir, returns, meta_ok,
                        predictions.get("base_hgb_latency", 0.0)))
    rows.append(metrics("soft_reverse_matched_meta_sample",
                        directional_score(np.nan_to_num(predictions["soft_reverse"], nan=0.5)),
                        returns, meta_ok & np.isfinite(predictions["soft_reverse"]),
                        predictions.get("soft_reverse_latency", 0.0)))
    for threshold in (0.45, 0.55, 0.65):
        rows.append(metrics(f"stacked_failure_filter_p{threshold:.2f}",
                            base_dir, returns, meta_ok & (failure_prob < threshold),
                            predictions.get("base_hgb_latency", 0.0)))
        rows.append(metrics(f"conditional_inversion_p{threshold:.2f}",
                            -base_dir, returns, meta_ok & (failure_prob >= threshold),
                            predictions.get("base_hgb_latency", 0.0)))

    results = {"instrument": "VN30F1M", "bar_interval_minutes": 5,
               "decision": "after completed bar t", "target": "next contiguous bar open-to-close",
               "cost_bps_round_trip": COST_BPS, "samples": int(n),
               "evaluation_samples": int(eval_mask.sum()), "folds": FOLDS,
               "latency_note": "batch inference milliseconds per sample; not feed-to-signal latency",
               "workflows": rows}
    output.mkdir(parents=True, exist_ok=True)
    (output / "benchmark.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(rows).to_csv(output / "benchmark.csv", index=False)
    (output / "predictions.csv").write_text(pd.DataFrame({
        "timestamp": meta["timestamp"], "actual_return": returns,
        "base_probability_up": predictions["base_hgb"], "failure_probability": failure_prob,
    }).to_csv(index=False))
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
