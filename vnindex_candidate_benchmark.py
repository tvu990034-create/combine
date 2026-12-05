from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COST_BPS = 2.0
WARMUP_FRACTION = 0.50
VALIDATION_WINDOWS = ((0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90))
N_FOLDS = len(VALIDATION_WINDOWS)
BASE_FEATURE_GROUPS = {
    "returns": ["ret_1", "ret_2", "ret_3", "ret_6", "ret_12", "ret_24",
                "ret_mean_5", "ret_mean_10", "ret_mean_20"],
    "candle": ["body", "range", "close_loc", "upper_wick", "lower_wick",
               "gap", "body_range", "close_change_open"],
    "trend": ["ema_gap_5", "ema_gap_12", "ema_gap_20", "ema_gap_50",
              "price_z_20", "price_z_50", "session_open_ret"],
    "volume": ["log_volume", "volume_z_20", "volume_z_50",
               "volume_ratio_20", "dollar_volume_z_20"],
    "session": ["session_index", "session_range_pos", "session_return",
                "session_range", "minute_sin", "minute_cos"],
    "calendar": ["weekday_sin", "weekday_cos", "month_sin", "month_cos"],
}
VN_FEATURES = sum((BASE_FEATURE_GROUPS[k] for k in (
    "returns", "candle", "trend", "volume", "session", "calendar"
)), [])
REVERSE_FEATURES = [
    "reverse_volume_z20", "reverse_bb_z20", "reverse_event",
    "reverse_score", "reverse_vol_surge3", "reverse_three_down_volume",
    "reverse_volatility"
]


def load_bars(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = sorted(set(required) - set(d.columns))
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    for c in required[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=required).sort_values("timestamp")
    d = d.drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    return d


def build_vnindex_features(d: pd.DataFrame):
    """Reproduce the VNINDEX optimizer's causal feature and target construction."""
    o, h, l, c, v = (d[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    lr = np.log(c / c.shift(1))
    bar_range = (h - l) / c
    log_volume = np.log1p(v)
    x = pd.DataFrame(index=d.index)
    for lag in (1, 2, 3, 6, 12, 24):
        x[f"ret_{lag}"] = np.log(c / c.shift(lag))
    for w in (5, 10, 20):
        x[f"ret_mean_{w}"] = lr.rolling(w, min_periods=w).mean()
    for w in (5, 10, 20, 50):
        x[f"vol_{w}"] = lr.rolling(w, min_periods=w).std()
    x["body"] = (c - o) / o
    x["range"] = bar_range
    span = (h - l).replace(0, np.nan)
    x["close_loc"] = (c - l) / span - 0.5
    x["upper_wick"] = (h - np.maximum(o, c)) / c
    x["lower_wick"] = (np.minimum(o, c) - l) / c
    x["gap"] = o / c.shift(1) - 1.0
    x["body_range"] = (c - o) / (h - l).replace(0, np.nan)
    x["close_change_open"] = c / o - 1.0
    for w in (5, 12, 20, 50):
        ema = c.ewm(span=w, adjust=False, min_periods=w).mean()
        x[f"ema_gap_{w}"] = c / ema - 1.0
    for w in (20, 50):
        mean = c.rolling(w, min_periods=w).mean()
        std = c.rolling(w, min_periods=w).std().replace(0, np.nan)
        x[f"price_z_{w}"] = (c - mean) / std
    rmean10 = bar_range.rolling(10, min_periods=10).mean()
    rmean20 = bar_range.rolling(20, min_periods=20).mean()
    x["range_mean_10"], x["range_mean_20"] = rmean10, rmean20
    rstd20 = bar_range.rolling(20, min_periods=20).std().replace(0, np.nan)
    x["range_z_20"] = (bar_range - rmean20) / rstd20
    x["log_volume"] = log_volume
    for w in (20, 50):
        mean = log_volume.rolling(w, min_periods=w).mean()
        std = log_volume.rolling(w, min_periods=w).std().replace(0, np.nan)
        x[f"volume_z_{w}"] = (log_volume - mean) / std
    mean_v = v.rolling(20, min_periods=20).mean().replace(0, np.nan)
    x["volume_ratio_20"] = v / mean_v
    dv = np.log1p(c * v)
    dv_mean = dv.rolling(20, min_periods=20).mean()
    dv_std = dv.rolling(20, min_periods=20).std().replace(0, np.nan)
    x["dollar_volume_z_20"] = (dv - dv_mean) / dv_std

    ts = d["timestamp"]
    minute = ts.dt.hour * 60 + ts.dt.minute
    weekday, month = ts.dt.day_of_week, ts.dt.month
    x["minute_sin"] = np.sin(2 * np.pi * minute / 1440.0)
    x["minute_cos"] = np.cos(2 * np.pi * minute / 1440.0)
    x["weekday_sin"] = np.sin(2 * np.pi * weekday / 7.0)
    x["weekday_cos"] = np.cos(2 * np.pi * weekday / 7.0)
    x["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    x["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    segment = (ts.diff().dt.total_seconds().ne(300)).cumsum()
    g = d.groupby(segment, sort=False)
    sh, sl, so = g["high"].cummax(), g["low"].cummin(), g["open"].transform("first")
    x["session_index"] = g.cumcount() + 1
    x["session_open_ret"] = c / so - 1.0
    x["session_return"] = c / so - 1.0
    sspan = (sh - sl).replace(0, np.nan)
    x["session_range_pos"] = (c - sl) / sspan - 0.5
    x["session_range"] = sspan / c

    next_ret = (c.shift(-1) - o.shift(-1)) / o.shift(-1)
    contiguous = ts.shift(-1).sub(ts).dt.total_seconds().eq(300)
    valid = contiguous & next_ret.notna() & x.notna().all(axis=1)
    finite = np.isfinite(x.loc[valid].to_numpy(dtype=float)).all(axis=1)
    positions = np.flatnonzero(valid.to_numpy())[np.flatnonzero(finite)]
    x = x.iloc[positions].reset_index(drop=True)
    yret = next_ret.iloc[positions].to_numpy(dtype=float)
    times = ts.iloc[positions].reset_index(drop=True)

    # Reverse features are aligned by the decision-bar timestamp. The selected
    # REVERSE rule uses raw-volume rolling z20 and Bollinger z20.
    raw_vol_z20 = (v - v.rolling(20, min_periods=10).mean()) / (v.rolling(20, min_periods=10).std() + 1e-12)
    bb_mid = c.rolling(20, min_periods=20).mean()
    bb_z20 = (c - bb_mid) / (c.rolling(20, min_periods=20).std() + 1e-12)
    ret1 = c.pct_change()
    event = ((raw_vol_z20 > 2.0) & (bb_z20.abs() < 1.0)).astype(float)
    rev = pd.DataFrame({
        "timestamp": ts,
        "reverse_volume_z20": raw_vol_z20,
        "reverse_bb_z20": bb_z20,
        "reverse_event": event,
        "reverse_score": event * np.sign(ret1),
        "reverse_vol_surge3": (raw_vol_z20 > 3.0).astype(float) * np.sign(ret1),
        "reverse_three_down_volume": ((ret1 < 0) & (ret1.shift(1) < 0)
                                      & (ret1.shift(2) < 0) & (raw_vol_z20 > 1)).astype(float),
        "reverse_volatility": lr_rolling_std(c),
    })
    aligned = pd.DataFrame({"timestamp": times}).merge(rev, on="timestamp", how="left")
    x = pd.concat([x, aligned[REVERSE_FEATURES]], axis=1)
    ok = x.notna().all(axis=1) & np.isfinite(x.to_numpy(dtype=float)).all(axis=1)
    x = x.loc[ok].reset_index(drop=True)
    yret = yret[ok.to_numpy()]
    times = times.loc[ok].reset_index(drop=True)
    y = (yret > 0).astype(int)
    return x, y, yret, times


def lr_rolling_std(c: pd.Series) -> pd.Series:
    lr = np.log(c / c.shift(1))
    return lr.rolling(20, min_periods=20).std()


def cost_classes(returns: np.ndarray) -> np.ndarray:
    cost = COST_BPS / 10000.0
    return np.where(returns < -cost, 0, np.where(returns > cost, 2, 1)).astype(int)


def make_vnindex_model(seed: int = 20262513):
    # Exact settings from the currently saved VNINDEX best candidate.
    return ExtraTreesClassifier(
        n_estimators=350, class_weight="balanced", max_depth=10,
        max_features=1.0, min_samples_leaf=25, random_state=seed,
        n_jobs=-1, bootstrap=False
    )


def predict_score(model, features: pd.DataFrame) -> np.ndarray:
    p = model.predict_proba(features)
    lookup = {int(k): p[:, i] for i, k in enumerate(model.classes_)}
    p_short = lookup.get(0, np.zeros(len(features)))
    p_long = lookup.get(2, np.zeros(len(features)))
    return np.clip(0.5 + 0.5 * (p_long - p_short), 1e-5, 1 - 1e-5)


def threshold_from_calibration(p: np.ndarray, returns: np.ndarray,
                               min_coverage: float = 0.50,
                               min_signals: int = 250) -> float:
    confidence = np.abs(p - 0.5)
    directional = confidence > 1e-12
    best = None
    for q in np.linspace(0.0, 0.50, 101):
        threshold = float(np.quantile(confidence, q))
        mask = directional & (confidence >= threshold - 1e-12)
        count = int(mask.sum())
        if count < min_signals or mask.mean() < min_coverage:
            continue
        d = np.where(p >= 0.5, 1.0, -1.0)
        net = d * returns - COST_BPS / 10000.0
        wins = int(np.sum(net[mask] > 0))
        wr = wins / count
        # Use Wilson lower bound, then WR, then coverage; calibration only.
        z = 1.96
        phat = wr
        den = 1 + z*z/count
        lo = (phat + z*z/(2*count) - z*np.sqrt(phat*(1-phat)/count + z*z/(4*count*count))) / den
        key = (lo, wr, float(mask.mean()))
        if best is None or key > best[0]:
            best = (key, threshold)
    return best[1] if best else 0.0


def metrics(name: str, direction: np.ndarray, returns: np.ndarray,
            mask: np.ndarray, timestamps: pd.Series, latency_ms: float = 0.0) -> dict:
    idx = np.flatnonzero(mask)
    n = len(idx)
    denom = len(returns)
    if n == 0:
        return {"workflow": name, "signals": 0, "coverage": 0.0,
                "accuracy": None, "net_win_rate": None, "profit_factor": None,
                "expectancy_bps": None, "wilson_95": [None, None],
                "trades_per_trading_year": 0.0, "inference_ms_per_prediction": latency_ms}
    d = direction[idx]
    gross = d * returns[idx] * 10000
    net = gross - COST_BPS
    win = net > 0
    wins = int(win.sum())
    p = wins / n
    z = 1.96
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    gain = float(net[net > 0].sum())
    loss = float(-net[net < 0].sum())
    eval_days = max(1, timestamps.dt.normalize().nunique())
    return {
        "workflow": name, "signals": n, "coverage": float(n / max(1, denom)),
        "accuracy": float(np.mean(d == np.where(returns[idx] > 0, 1, -1))),
        "net_win_rate": float(p), "wilson_95": [float(max(0, center-half)), float(min(1, center+half))],
        "profit_factor": float(gain/loss) if loss > 0 else None,
        "expectancy_bps": float(net.mean()),
        "trades_per_trading_year": float(n / eval_days * 252),
        "inference_ms_per_prediction": float(latency_ms)
    }


def run(data_path: Path, output: Path) -> dict:
    bars = load_bars(data_path)
    X, y, returns, times = build_vnindex_features(bars)
    n = len(X)
    if n < 5000:
        raise ValueError(f"Only {n} aligned samples available.")
    # The production optimizer searches on 50%-90% chronological development
    # observations and leaves the final 10% out of candidate selection.
    folds = []
    for a, b in VALIDATION_WINDOWS:
        folds.append((int(n*a), int(n*b)))
    base_p = np.full(n, np.nan)
    augmented_p = np.full(n, np.nan)
    base_selected = np.zeros(n, dtype=bool)
    augmented_selected = np.zeros(n, dtype=bool)
    base_fold_thresholds, augmented_fold_thresholds = [], []
    latency_base, latency_aug = [], []

    base_cols = VN_FEATURES
    augmented_cols = VN_FEATURES + REVERSE_FEATURES
    for fold_no, (val_start, val_end) in enumerate(folds, 1):
        train_end = val_start - 1
        calibration_size = max(500, int(train_end * 0.20))
        fit_end = train_end - calibration_size
        if fit_end < 1500:
            raise ValueError("Not enough training rows for saved-candidate reproduction.")
        # Purge one sample at each fit/calibration/validation boundary.
        fit_slice = slice(0, fit_end - 1)
        cal_slice = slice(fit_end, train_end)
        val_slice = slice(val_start, val_end)
        y_fit = cost_classes(returns[fit_slice])
        for cols, out_prob, out_mask, thrs, latencies in (
            (base_cols, base_p, base_selected, base_fold_thresholds, latency_base),
            (augmented_cols, augmented_p, augmented_selected, augmented_fold_thresholds, latency_aug),
        ):
            model = make_vnindex_model()
            model.fit(X.iloc[fit_slice][cols], y_fit)
            pcal = predict_score(model, X.iloc[cal_slice][cols])
            threshold = threshold_from_calibration(pcal, returns[cal_slice])
            thrs.append(threshold)
            pval = predict_score(model, X.iloc[val_slice][cols])
            out_prob[val_start:val_end] = pval
            selected = (np.abs(pval - 0.5) > 1e-12) & (np.abs(pval - 0.5) >= threshold - 1e-12)
            out_mask[val_start:val_end] = selected
            one = X.iloc[val_end-1:val_end][cols]
            t0 = time.perf_counter()
            for _ in range(20):
                predict_score(model, one)
            latencies.append((time.perf_counter()-t0)*1000/20)

    oos = np.zeros(n, dtype=bool)
    for start, end in folds:
        oos[start:end] = True
    base_dir = np.where(base_p >= 0.5, 1, -1)
    aug_dir = np.where(augmented_p >= 0.5, 1, -1)
    rows = []
    eval_times = times.loc[oos].reset_index(drop=True)
    rows.append(metrics("vnindex_saved_best_candidate_all_bars",
                        base_dir[oos], returns[oos], np.ones(int(oos.sum()), dtype=bool),
                        eval_times, float(np.mean(latency_base))))
    rows.append(metrics("vnindex_saved_best_candidate_calibrated_policy",
                        base_dir[oos], returns[oos], base_selected[oos],
                        eval_times, float(np.mean(latency_base))))
    rows.append(metrics("vnindex_saved_candidate_plus_reverse_features_all_bars",
                        aug_dir[oos], returns[oos], np.ones(int(oos.sum()), dtype=bool),
                        eval_times, float(np.mean(latency_aug))))
    rows.append(metrics("vnindex_saved_candidate_plus_reverse_features_policy",
                        aug_dir[oos], returns[oos], augmented_selected[oos],
                        eval_times, float(np.mean(latency_aug))))

    # Reverse selected hard filter and conditional signal correction.
    ev = X["reverse_event"].to_numpy() > 0
    reverse_only = oos & ev
    rows.append(metrics("reverse_selected_od_vol_normal_price_inverted_only",
                        -np.sign(X["reverse_score"].to_numpy()[oos]),
                        returns[oos], reverse_only[oos], eval_times, 0.0))
    rows.append(metrics("vnindex_exclude_reverse_event",
                        base_dir[oos], returns[oos], (oos & ~ev)[oos],
                        eval_times, float(np.mean(latency_base))))
    event_corrected = base_dir.copy()
    event_corrected[ev] *= -1
    rows.append(metrics("vnindex_conditional_reverse_event_inversion",
                        event_corrected[oos], returns[oos], np.ones(int(oos.sum()), dtype=bool),
                        eval_times, float(np.mean(latency_base))))

    # Failure detector and direct stacker are fitted only to historical OOF
    # predictions from earlier validation folds. The first fold uses VNINDEX
    # fallback because no prior OOF error history exists yet.
    fail_probs = {k: np.full(n, np.nan) for k in ("logistic", "forest", "hgb")}
    stack_probs = {k: np.full(n, np.nan) for k in ("logistic", "hgb")}
    meta_cols = REVERSE_FEATURES + ["base_probability", "base_margin"]
    meta_X = X[REVERSE_FEATURES].copy()
    meta_X["base_probability"] = base_p
    meta_X["base_margin"] = np.abs(base_p - 0.5)

    for fold_no, (start, end) in enumerate(folds, 1):
        prior = oos & (np.arange(n) < start) & np.isfinite(base_p)
        if int(prior.sum()) < 500:
            continue
        prior_d = base_dir[prior]
        fail_y = (prior_d * returns[prior] * 10000 <= COST_BPS).astype(int)
        if np.unique(fail_y).size >= 2:
            for kind in fail_probs:
                detector = (
                    make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=0.1, max_iter=600, class_weight="balanced"))
                    if kind == "logistic" else
                    make_pipeline(SimpleImputer(strategy="median"),
                                  RandomForestClassifier(n_estimators=150, min_samples_leaf=30,
                                                         class_weight="balanced_subsample",
                                                         n_jobs=-1, random_state=SEED+fold_no))
                    if kind == "forest" else
                    make_pipeline(SimpleImputer(strategy="median"),
                                  HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7,
                                                                 l2_regularization=5.0,
                                                                 random_state=SEED+fold_no))
                )
                detector.fit(meta_X.loc[prior, meta_cols], fail_y)
                fail_probs[kind][start:end] = detector.predict_proba(meta_X.iloc[start:end][meta_cols])[:, 1]

        # Direct stacking asks the meta-model to predict the next direction
        # from base prediction plus reverse-context features.
        stack_y = y[prior]
        if np.unique(stack_y).size >= 2:
            for kind in stack_probs:
                stacker = (
                    make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=0.1, max_iter=600, class_weight="balanced"))
                    if kind == "logistic" else
                    make_pipeline(SimpleImputer(strategy="median"),
                                  HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7,
                                                                 l2_regularization=5.0,
                                                                 random_state=SEED+50+fold_no))
                )
                stacker.fit(meta_X.loc[prior, meta_cols], stack_y)
                stack_probs[kind][start:end] = stacker.predict_proba(meta_X.iloc[start:end][meta_cols])[:, 1]

    # Report the failure detector policies with cold-start fallback on the
    # first OOS block. Every block still receives a direction each 5 minutes.
    for kind, fp in fail_probs.items():
        available = oos & np.isfinite(fp)
        for threshold in (0.40, 0.50, 0.60, 0.70):
            policy_dir = base_dir.copy()
            policy_dir[available & (fp >= threshold)] *= -1
            rows.append(metrics(f"failure_detector_conditional_inversion_{kind}_{threshold:.2f}",
                                policy_dir[oos], returns[oos], np.ones(int(oos.sum()), dtype=bool),
                                eval_times, float(np.mean(latency_base))))
            accept = oos & (~available | (fp < threshold))
            rows.append(metrics(f"failure_detector_abstain_{kind}_{threshold:.2f}",
                                base_dir[oos], returns[oos], accept[oos],
                                eval_times, float(np.mean(latency_base))))
    for kind, sp in stack_probs.items():
        available = oos & np.isfinite(sp)
        stack_dir = base_dir.copy()
        stack_dir[available] = np.where(sp[available] >= 0.5, 1, -1)
        rows.append(metrics(f"direct_oof_stacking_{kind}_all_bars",
                            stack_dir[oos], returns[oos], np.ones(int(oos.sum()), dtype=bool),
                            eval_times, float(np.mean(latency_base))))

    fold_rows = []
    for fold_no, (start, end) in enumerate(folds, 1):
        m = np.zeros(n, dtype=bool); m[start:end] = True
        fold_rows.append(metrics(f"vnindex_saved_candidate_fold_{fold_no}",
                                 base_dir[m], returns[m], np.ones(int(m.sum()), dtype=bool),
                                 times.iloc[start:end].reset_index(drop=True),
                                 float(latency_base[fold_no-1])))
        fold_rows.append(metrics(f"vnindex_plus_reverse_features_fold_{fold_no}",
                                 aug_dir[m], returns[m], np.ones(int(m.sum()), dtype=bool),
                                 times.iloc[start:end].reset_index(drop=True),
                                 float(latency_aug[fold_no-1])))

    result = {
        "benchmark": "saved VNINDEX production candidate with REVERSE integration",
        "instrument": "VN30F1M",
        "bar_minutes": 5,
        "decision_time": "after completed bar t",
        "target": "next contiguous bar open-to-close return",
        "cost_bps_round_trip": COST_BPS,
        "source_vnindex_branch": "research/vn30f1m-advanced-equations",
        "source_vnindex_saved_candidate_id": "0b2ee64be181aeac",
        "source_vnindex_iteration": 1308,
        "source_candidate": {
            "family": "ExtraTreesClassifier",
            "n_estimators": 350, "max_depth": 10, "max_features": 1.0,
            "min_samples_leaf": 25, "class_weight": "balanced",
            "seed": 20262513, "target": "cost-aware three classes"
        },
        "samples": int(n),
        "oos_samples": int(oos.sum()),
        "oos_start": str(times.iloc[int(n*0.5)]),
        "oos_end": str(times.iloc[int(n*0.9)-1]),
        "folds": N_FOLDS,
        "fold_thresholds_base": base_fold_thresholds,
        "fold_thresholds_augmented": augmented_fold_thresholds,
        "reverse_selected_rule": "volume_z_20 > 2 and abs(bb_z_20) < 1; signal=event*sign(ret_1)",
        "workflows": rows,
        "fold_results": fold_rows,
        "notes": [
            "This benchmark reproduces the saved VNINDEX candidate and its cost-aware label construction from the pinned research branch.",
            "Reverse selected rule is reproduced from REVERSE src/reverse/worst_predictor/outdated.py.",
            "Meta-models train only on earlier chronological out-of-fold base predictions.",
            "First OOS block uses the VNINDEX baseline as a cold-start fallback.",
            "All-bars workflows emit a direction for every eligible next-contiguous 5-minute candle; abstention variants may skip trades.",
            "The final 10% of the historical sequence is excluded from this benchmark because the source optimizer reserves it as a frozen holdout.",
            "OHLCV backtest fills remain an approximation, not live bid/ask execution."
        ]
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "production_candidate_benchmark.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(rows).to_csv(output / "production_candidate_benchmark.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(output / "production_candidate_folds.csv", index=False)
    pd.DataFrame({
        "timestamp": times,
        "next_return": returns,
        "vnindex_probability_up": base_p,
        "vnindex_plus_reverse_probability_up": augmented_p,
        "reverse_event": X["reverse_event"],
        "reverse_score": X["reverse_score"],
        **{f"failure_probability_{k}": v for k, v in fail_probs.items()},
        **{f"stack_probability_up_{k}": v for k, v in stack_probs.items()}
    }).to_csv(output / "production_candidate_predictions.csv", index=False)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("reports"))
    args = p.parse_args()
    print(json.dumps(run(args.data, args.output), indent=2))


if __name__ == "__main__":
    main()
