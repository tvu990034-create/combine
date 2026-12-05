from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

COST_BPS = 2.0
WARMUP_FRACTION = 0.50
VALIDATION_WINDOWS = ((0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90))
MIN_CALIBRATION_SIGNALS = 250
MIN_COVERAGE = 0.50
SELECTOR_WINDOWS = (10, 25, 50)
BOOTSTRAP_REPS = 2000
BOOTSTRAP_BLOCK_TRADES = 5
SOURCE_HISTORY_CUTOFF = pd.Timestamp("2026-10-28 06:00:00")
EXPECTED_VNINDEX_SAMPLES = 44720

# Exact saved VNINDEX checkpoint candidate, read from the research branch state.
VNINDEX_CANDIDATE = {
    "candidate_id": "0b2ee64be181aeac",
    "iteration": 1308,
    "seed": 20262513,
    "features": [
        "ret_1", "ret_2", "ret_3", "ret_6", "ret_12", "ret_24",
        "ret_mean_5", "ret_mean_10", "ret_mean_20",
        "body", "range", "close_loc", "upper_wick", "lower_wick",
        "gap", "body_range", "close_change_open",
        "ema_gap_5", "ema_gap_12", "ema_gap_20", "ema_gap_50",
        "price_z_20", "price_z_50", "session_open_ret",
        "log_volume", "volume_z_20", "volume_z_50",
        "volume_ratio_20", "dollar_volume_z_20",
        "session_index", "session_range_pos", "session_return",
        "session_range", "minute_sin", "minute_cos",
        "weekday_sin", "weekday_cos", "month_sin", "month_cos",
    ],
    "params": {
        "n_estimators": 350,
        "class_weight": "balanced",
        "max_depth": 10,
        "max_features": 1.0,
        "min_samples_leaf": 25,
        "bootstrap": False,
    },
}

VNINDEX_SOURCE_STATE_SHA = "bf285c77f78538afbe1c0f57da3bd6b4633d84dd"
VNINDEX_SOURCE_CODE_SHA = "b7a10448533efa6a9a441fe3ec962379e05d81f8"
REVERSE_REPORT_SHA = "3e188f3a803ffdc4ce91c72769054d1af1da2fad"
REVERSE_FEATURES_SHA = "c6517e45e89acd3c01e69d4cf67493d624fe2e38"
REVERSE_RULE_SHA = "a43be3260713c597b1c08f9baf77d45d7c458676"


def load_bars(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for name in required[1:]:
        df[name] = pd.to_numeric(df[name], errors="coerce")
    df = (df.dropna(subset=required)
            .sort_values("timestamp")
            .drop_duplicates("timestamp", keep="last")
            .reset_index(drop=True))
    if df.empty:
        raise ValueError("No valid OHLCV bars")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (df["volume"] < 0).any():
        raise ValueError("Volume cannot be negative")
    return df


def build_features_like_vnindex(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.Series, np.ndarray, np.ndarray, np.ndarray]:
    """Port of VNINDEX build_features plus the exact selected REVERSE score."""
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float)
    lr = np.log(c / c.shift(1))
    bar_range = (h - l) / c
    log_volume = np.log1p(v)
    x = pd.DataFrame(index=df.index)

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

    range_mean_10 = bar_range.rolling(10, min_periods=10).mean()
    range_mean_20 = bar_range.rolling(20, min_periods=20).mean()
    x["range_mean_10"] = range_mean_10
    x["range_mean_20"] = range_mean_20
    range_std_20 = bar_range.rolling(20, min_periods=20).std().replace(0, np.nan)
    x["range_z_20"] = (bar_range - range_mean_20) / range_std_20

    x["log_volume"] = log_volume
    for w in (20, 50):
        mean = log_volume.rolling(w, min_periods=w).mean()
        std = log_volume.rolling(w, min_periods=w).std().replace(0, np.nan)
        x[f"volume_z_{w}"] = (log_volume - mean) / std
    mean_v20 = v.rolling(20, min_periods=20).mean().replace(0, np.nan)
    x["volume_ratio_20"] = v / mean_v20
    dollar_volume = np.log1p(c * v)
    dv_mean = dollar_volume.rolling(20, min_periods=20).mean()
    dv_std = dollar_volume.rolling(20, min_periods=20).std().replace(0, np.nan)
    x["dollar_volume_z_20"] = (dollar_volume - dv_mean) / dv_std

    ts = df["timestamp"]
    minute = ts.dt.hour * 60 + ts.dt.minute
    weekday = ts.dt.day_of_week
    month = ts.dt.month
    x["minute_sin"] = np.sin(2 * np.pi * minute / 1440.0)
    x["minute_cos"] = np.cos(2 * np.pi * minute / 1440.0)
    x["weekday_sin"] = np.sin(2 * np.pi * weekday / 7.0)
    x["weekday_cos"] = np.cos(2 * np.pi * weekday / 7.0)
    x["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    x["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    # Match the saved optimizer's session segmentation and trailing session state.
    segment_id = (ts.diff().dt.total_seconds().ne(300)).cumsum()
    grouped = df.groupby(segment_id, sort=False)
    session_count = grouped.cumcount() + 1
    session_high = grouped["high"].cummax()
    session_low = grouped["low"].cummin()
    session_open = grouped["open"].transform("first")
    x["session_index"] = session_count.astype(float)
    x["session_open_ret"] = c / session_open - 1.0
    x["session_return"] = c / session_open - 1.0
    session_span = (session_high - session_low).replace(0, np.nan)
    x["session_range_pos"] = (c - session_low) / session_span - 0.5
    x["session_range"] = session_span / c

    # Exact Reverse feature equations for its selected OD_vol_normal_price rule.
    ret1 = c.pct_change()
    reverse_volume_z20 = (v - v.rolling(20, min_periods=10).mean()) / (
        v.rolling(20, min_periods=10).std() + 1e-12
    )
    bb_mid = c.rolling(20, min_periods=20).mean()
    bb_std = c.rolling(20, min_periods=20).std()
    reverse_bb_z20 = (c - bb_mid) / (bb_std + 1e-12)
    reverse_event = ((reverse_volume_z20 > 2.0) & (reverse_bb_z20.abs() < 1.0))
    reverse_score = reverse_event.astype(float) * np.sign(ret1)

    next_timestamp = ts.shift(-1)
    contiguous = (next_timestamp - ts).dt.total_seconds().eq(300)
    next_open = o.shift(-1)
    next_close = c.shift(-1)
    next_return = (next_close - next_open) / next_open
    # Match VNINDEX's full feature frame validity rule before selecting candidate columns.
    valid = contiguous & next_return.notna() & x.notna().all(axis=1)
    x = x.loc[valid].replace([np.inf, -np.inf], np.nan)
    finite = np.isfinite(x.to_numpy(dtype=float)).all(axis=1)
    valid_positions = np.flatnonzero(valid.to_numpy())
    positions = valid_positions[np.flatnonzero(finite)]
    x = x.iloc[np.flatnonzero(finite)][VNINDEX_CANDIDATE["features"]].astype(float).reset_index(drop=True)
    returns = next_return.iloc[positions].to_numpy(dtype=float)
    times = ts.iloc[positions].reset_index(drop=True)
    reverse_score = reverse_score.iloc[positions].to_numpy(dtype=float)
    reverse_volume_z20 = reverse_volume_z20.iloc[positions].to_numpy(dtype=float)
    reverse_bb_z20 = reverse_bb_z20.iloc[positions].to_numpy(dtype=float)
    reverse_direction = np.where(reverse_score > 0, -1, np.where(reverse_score < 0, 1, 0)).astype(int)
    if not (len(x) == len(returns) == len(times) == len(reverse_direction)):
        raise RuntimeError("Feature, label, time and Reverse-signal alignment failed")
    labels = (returns > 0).astype(int)
    return x, labels, returns, times, reverse_direction, reverse_volume_z20, reverse_bb_z20


def make_vnindex_candidate():
    p = VNINDEX_CANDIDATE["params"]
    return ExtraTreesClassifier(
        n_estimators=p["n_estimators"],
        class_weight=p["class_weight"],
        max_depth=p["max_depth"],
        max_features=p["max_features"],
        min_samples_leaf=p["min_samples_leaf"],
        bootstrap=p["bootstrap"],
        random_state=VNINDEX_CANDIDATE["seed"],
        n_jobs=-1,
    )


def cost_aware_classes(returns: np.ndarray) -> np.ndarray:
    cost = COST_BPS / 10000.0
    return np.where(returns < -cost, 0, np.where(returns > cost, 2, 1)).astype(int)


def cost_aware_probability(model, X: pd.DataFrame) -> np.ndarray:
    raw = model.predict_proba(X)
    by_class = {int(label): raw[:, i] for i, label in enumerate(model.classes_)}
    p_short = by_class.get(0, np.zeros(len(X), dtype=float))
    p_long = by_class.get(2, np.zeros(len(X), dtype=float))
    return np.clip(0.5 + 0.5 * (p_long - p_short), 1e-5, 1.0 - 1e-5)


def wilson_lower(wins: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    p = wins / n
    den = 1 + z * z / n
    return float((p + z*z/(2*n) - z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))) / den)


def policy_threshold(prob: np.ndarray, returns: np.ndarray) -> tuple[float, dict]:
    """Exact VNINDEX confidence-threshold selection rule and default constraints."""
    confidence = np.abs(prob - 0.5)
    directional = confidence > 1e-12
    best = None
    for q in np.linspace(0.0, 0.50, 101):
        threshold = float(np.quantile(confidence, q))
        mask = directional & (confidence >= threshold - 1e-12)
        count = int(mask.sum())
        coverage = float(mask.mean())
        if count < MIN_CALIBRATION_SIGNALS or coverage + 1e-12 < MIN_COVERAGE:
            continue
        direction = np.where(prob >= 0.5, 1.0, -1.0)
        net = direction * returns - COST_BPS / 10000.0
        wins = int(np.sum(net[mask] > 0))
        wr = wins / count
        score = (wilson_lower(wins, count), wr, coverage)
        if best is None or score > best[0]:
            best = (score, threshold, {
                "threshold": threshold,
                "signals": count,
                "coverage": coverage,
                "wins": wins,
                "net_win_rate": wr,
                "wilson_95_lower_bound": score[0],
            })
    if best is None:
        return 0.0, {"threshold": 0.0, "signals": len(prob), "coverage": 1.0}
    return best[1], best[2]


def rolling_router(
    base_dir: np.ndarray,
    base_active: np.ndarray,
    reverse_dir: np.ndarray,
    returns: np.ndarray,
    window: int,
) -> tuple[np.ndarray, dict]:
    """Choose between models using only outcomes of earlier overlapping signals."""
    selected_dir = np.asarray(base_dir, dtype=int).copy()
    overlap = np.asarray(base_active, dtype=bool) & (np.asarray(reverse_dir) != 0)
    event_indices = np.flatnonzero(overlap)
    history_base: list[float] = []
    history_reverse: list[float] = []
    reverse_choices = 0
    choices_after_warmup = 0
    for idx in event_indices:
        # All entries in history are from earlier completed target candles.
        if len(history_base) >= window:
            base_mean = float(np.mean(history_base[-window:]))
            reverse_mean = float(np.mean(history_reverse[-window:]))
            if reverse_mean > base_mean:
                selected_dir[idx] = int(reverse_dir[idx])
                reverse_choices += 1
            choices_after_warmup += 1
        # Current outcome is appended only after making this timestamp's choice.
        base_reward = float(base_dir[idx] * returns[idx] * 10000.0 - COST_BPS)
        reverse_reward = float(reverse_dir[idx] * returns[idx] * 10000.0 - COST_BPS)
        history_base.append(base_reward)
        history_reverse.append(reverse_reward)
    return selected_dir, {
        "overlap_decisions": int(len(event_indices)),
        "router_decisions_after_warmup": int(choices_after_warmup),
        "reverse_selected_count": int(reverse_choices),
        "history_window": int(window),
    }


def score_metrics(
    name: str,
    direction: np.ndarray,
    returns: np.ndarray,
    active: np.ndarray,
    total_oos: int,
    timestamps: pd.Series,
) -> dict:
    mask = np.asarray(active, dtype=bool)
    idx = np.flatnonzero(mask)
    n = len(idx)
    if n == 0:
        return {
            "workflow": name, "trades": 0, "coverage": 0.0,
            "directional_accuracy": None, "net_win_rate": None,
            "wilson_95": [None, None], "profit_factor": None,
            "expectancy_bps": None, "trades_per_252_trading_days": 0.0,
            "max_drawdown": None,
        }
    d = np.asarray(direction, dtype=float)[idx]
    gross = d * returns[idx] * 10000.0
    net = gross - COST_BPS
    win = net > 0
    wins = int(win.sum())
    lower = wilson_lower(wins, n)
    p = wins / n
    z = 1.96
    den = 1 + z*z/n
    centre = p + z*z/(2*n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    gross_positive = gross > 0
    gains = float(net[net > 0].sum())
    losses = float(-net[net < 0].sum())
    pf = float(gains / losses) if losses > 0 else None
    equity = np.cumprod(1.0 + net / 10000.0)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdown = equity / np.maximum(peaks, 1e-12) - 1.0
    n_days = max(1, timestamps.iloc[np.flatnonzero(np.ones(len(timestamps), dtype=bool))].dt.normalize().nunique())
    return {
        "workflow": name,
        "trades": int(n),
        "coverage": float(n / max(1, total_oos)),
        "directional_accuracy": float(gross_positive.mean()),
        "net_win_rate": float(p),
        "wilson_95": [float(max(0.0, centre-half)), float(min(1.0, centre+half))],
        "profit_factor": pf,
        "expectancy_bps": float(net.mean()),
        "total_net_bps": float(net.sum()),
        "trades_per_252_trading_days": float(n / n_days * 252.0),
        "max_drawdown": float(drawdown.min()),
    }


def stationary_bootstrap_mean_ci(values: np.ndarray, reps: int = BOOTSTRAP_REPS,
                                  expected_block: int = BOOTSTRAP_BLOCK_TRADES,
                                  seed: int = 20261205) -> list[float | None]:
    """Stationary bootstrap CI for paired trade-level net-return differences."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return [None, None]
    rng = np.random.default_rng(seed)
    p_restart = 1.0 / max(1, expected_block)
    means = np.empty(reps, dtype=float)
    # Vectorize across replications and process small batches to bound memory.
    batch_size = 250
    for start in range(0, reps, batch_size):
        stop = min(reps, start + batch_size)
        batch_n = stop - start
        indices = np.empty((batch_n, n), dtype=np.int32)
        indices[:, 0] = rng.integers(0, n, size=batch_n)
        for j in range(1, n):
            restart = rng.random(batch_n) < p_restart
            new_starts = rng.integers(0, n, size=batch_n)
            indices[:, j] = np.where(
                restart, new_starts, (indices[:, j - 1] + 1) % n
            )
        means[start:stop] = x[indices].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def paired_comparison(
    name: str,
    chosen_dir: np.ndarray,
    base_dir: np.ndarray,
    base_active: np.ndarray,
    returns: np.ndarray,
) -> dict:
    idx = np.flatnonzero(base_active)
    base_net = base_dir[idx] * returns[idx] * 10000.0 - COST_BPS
    chosen_net = chosen_dir[idx] * returns[idx] * 10000.0 - COST_BPS
    diff = chosen_net - base_net
    reverse_switches = int(np.sum(chosen_dir[idx] != base_dir[idx]))
    return {
        "selector": name,
        "matched_vnindex_trades": int(len(idx)),
        "reverse_switches": reverse_switches,
        "paired_mean_net_improvement_bps_per_trade": float(diff.mean()) if len(diff) else None,
        "paired_median_net_improvement_bps_per_trade": float(np.median(diff)) if len(diff) else None,
        "paired_stationary_bootstrap_95_ci_bps": stationary_bootstrap_mean_ci(diff),
        "positive_paired_trade_differences": int(np.sum(diff > 0)),
        "negative_paired_trade_differences": int(np.sum(diff < 0)),
    }


def build_oos_mask(n: int, fold_ranges: list[tuple[int, int]]) -> np.ndarray:
    """Include only the four predeclared development validation folds."""
    mask = np.zeros(n, dtype=bool)
    for start, end in fold_ranges:
        if not (0 <= start < end <= n):
            raise ValueError(f"Invalid validation range: {(start, end)} for n={n}")
        mask[start:end] = True
    return mask


def evaluate_fold_rows(
    fold_ranges: list[tuple[int, int]],
    timestamps: pd.Series,
    oos_returns: np.ndarray,
    oos_start: int,
    strategies: dict[str, tuple[np.ndarray, np.ndarray]],
) -> list[dict]:
    rows: list[dict] = []
    for fold_no, (start, end) in enumerate(fold_ranges, 1):
        sl = slice(start - oos_start, end - oos_start)
        fold_times = timestamps.iloc[start:end].reset_index(drop=True)
        for name, (directions, active) in strategies.items():
            rows.append(score_metrics(
                f"{name}_fold_{fold_no}",
                directions[sl], oos_returns[sl], active[sl],
                end - start, fold_times,
            ))
    return rows


def run(data_path: Path, output: Path) -> dict:
    bars = load_bars(data_path)
    # Match the saved VNINDEX checkpoint: the external audit begins at this timestamp.
    bars = bars.loc[bars["timestamp"] < SOURCE_HISTORY_CUTOFF].reset_index(drop=True)
    X, y, returns, timestamps, reverse_dir, reverse_volume_z20, reverse_bb_z20 = build_features_like_vnindex(bars)
    n = len(X)
    if n < 10000:
        raise ValueError(f"Only {n} eligible samples after native feature validation.")
    oos_start = int(n * WARMUP_FRACTION)
    fold_ranges = [(int(n * a), int(n * b)) for a, b in VALIDATION_WINDOWS]
    base_probability = np.full(n, np.nan, dtype=float)
    base_active = np.zeros(n, dtype=bool)
    calibration_thresholds: list[float] = []
    calibration_reports: list[dict] = []
    single_row_latency_ms: list[float] = []

    for fold_no, (val_start, val_end) in enumerate(fold_ranges, 1):
        train_end = val_start - 1
        calibration_size = max(MIN_CALIBRATION_SIGNALS * 2, int(train_end * 0.20))
        fit_end = train_end - calibration_size
        if fit_end < 1500:
            raise ValueError(f"Fold {fold_no}: insufficient fitting rows.")
        fit_slice = slice(0, fit_end - 1)
        cal_slice = slice(fit_end, train_end)
        val_slice = slice(val_start, val_end)
        model = make_vnindex_candidate()
        model.fit(X.iloc[fit_slice], cost_aware_classes(returns[fit_slice]))
        p_cal = cost_aware_probability(model, X.iloc[cal_slice])
        threshold, calibration_report = policy_threshold(p_cal, returns[cal_slice])
        p_val = cost_aware_probability(model, X.iloc[val_slice])
        base_probability[val_start:val_end] = p_val
        margin = np.abs(p_val - 0.5)
        base_active[val_start:val_end] = (margin > 1e-12) & (margin >= threshold - 1e-12)
        calibration_thresholds.append(float(threshold))
        calibration_reports.append(calibration_report)
        one = X.iloc[val_end - 1:val_end]
        t0 = time.perf_counter()
        for _ in range(30):
            cost_aware_probability(model, one)
        single_row_latency_ms.append((time.perf_counter() - t0) * 1000.0 / 30.0)

    # Selector metrics only cover the optimizer's original 50%-90% development folds.
    oos_indices = build_oos_mask(n, fold_ranges)
    eval_returns = returns[oos_indices]
    eval_times = timestamps.loc[oos_indices].reset_index(drop=True)
    eval_base_probability = base_probability[oos_indices]
    eval_base_dir = np.where(eval_base_probability >= 0.5, 1, -1).astype(int)
    eval_base_active = base_active[oos_indices]
    eval_reverse_dir = reverse_dir[oos_indices].astype(int)
    eval_reverse_active = eval_reverse_dir != 0
    total_oos = int(oos_indices.sum())
    latency = float(np.mean(single_row_latency_ms))

    # Baseline: original saved VNINDEX model and its original 50% coverage policy.
    strategies: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "vnindex_original_policy": (eval_base_dir, eval_base_active),
        "reverse_original_selected_rule_inverted": (eval_reverse_dir, eval_reverse_active),
    }

    # Static routing: use the inverted REVERSE signal only when both systems
    # would otherwise trade. This preserves the exact VNINDEX trade timestamps.
    overlap = eval_base_active & eval_reverse_active
    reverse_override_dir = eval_base_dir.copy()
    reverse_override_dir[overlap] = eval_reverse_dir[overlap]
    strategies["reverse_overrides_on_overlap"] = (reverse_override_dir, eval_base_active.copy())

    # Adaptive causal selectors: compare only earlier completed overlapping outcomes.
    router_diagnostics: dict[str, dict] = {}
    for window in SELECTOR_WINDOWS:
        selected, diagnostics = rolling_router(
            eval_base_dir, eval_base_active, eval_reverse_dir, eval_returns, window
        )
        name = f"rolling_selector_{window}"
        strategies[name] = (selected, eval_base_active.copy())
        router_diagnostics[name] = diagnostics

    # Additional diagnostic: Reverse takes priority even if VNINDEX abstains.
    reverse_priority_dir = eval_base_dir.copy()
    reverse_priority_dir[eval_reverse_active] = eval_reverse_dir[eval_reverse_active]
    strategies["reverse_priority_add_or_override"] = (
        reverse_priority_dir, eval_base_active | eval_reverse_active
    )

    results = []
    for name, (direction, active) in strategies.items():
        results.append(score_metrics(name, direction, eval_returns, active,
                                     total_oos, eval_times))

    paired = []
    for name in ("reverse_overrides_on_overlap", "rolling_selector_10",
                 "rolling_selector_25", "rolling_selector_50"):
        paired.append(paired_comparison(
            name, strategies[name][0], eval_base_dir, eval_base_active, eval_returns
        ))

    fold_results = evaluate_fold_rows(
        fold_ranges, timestamps, eval_returns, oos_start, strategies
    )

    # A selector is not promoted merely for beating the baseline by point estimate.
    # It must preserve coverage, produce enough switches, and beat baseline with
    # positive paired bootstrap lower bound; profitability is a separate gate.
    baseline = next(r for r in results if r["workflow"] == "vnindex_original_policy")
    gates = []
    for p in paired:
        candidate_row = next(r for r in results if r["workflow"] == p["selector"])
        ci = p["paired_stationary_bootstrap_95_ci_bps"]
        fold_deltas = []
        for fold_no in range(1, 5):
            b = next(r for r in fold_results if r["workflow"] == f"vnindex_original_policy_fold_{fold_no}")
            s = next(r for r in fold_results if r["workflow"] == f"{p['selector']}_fold_{fold_no}")
            fold_deltas.append(
                (s["expectancy_bps"] - b["expectancy_bps"])
                if s["expectancy_bps"] is not None and b["expectancy_bps"] is not None else None
            )
        gates.append({
            "selector": p["selector"],
            "coverage_matches_vnindex": abs(candidate_row["coverage"] - baseline["coverage"]) < 1e-12,
            "minimum_100_reverse_switches": p["reverse_switches"] >= 100,
            "paired_bootstrap_lower_bound_above_zero": bool(ci[0] is not None and ci[0] > 0),
            "positive_expectancy": bool(candidate_row["expectancy_bps"] is not None and candidate_row["expectancy_bps"] > 0),
            "profit_factor_above_one": bool(candidate_row["profit_factor"] is not None and candidate_row["profit_factor"] > 1),
            "at_least_3_of_4_folds_improve_expectancy": sum(x is not None and x > 0 for x in fold_deltas) >= 3,
            "fold_expectancy_deltas_bps": fold_deltas,
            "eligible_for_paper_test": bool(
                abs(candidate_row["coverage"] - baseline["coverage"]) < 1e-12
                and p["reverse_switches"] >= 100
                and ci[0] is not None and ci[0] > 0
                and candidate_row["expectancy_bps"] is not None and candidate_row["expectancy_bps"] > 0
                and candidate_row["profit_factor"] is not None and candidate_row["profit_factor"] > 1
                and sum(x is not None and x > 0 for x in fold_deltas) >= 3
            )
        })

    result = {
        "experiment": "native-predictor selector; no blended retraining",
        "instrument": "VN30F1M futures",
        "bar_interval_minutes": 5,
        "decision": "at close of each completed bar t",
        "target": "next contiguous 5-minute bar open-to-close return",
        "round_trip_cost_bps": COST_BPS,
        "source_history_cutoff_exclusive": SOURCE_HISTORY_CUTOFF.isoformat(),
        "data_rows_before_source_cutoff": int(len(bars)),
        "usable_decision_samples": int(n),
        "matches_saved_vnindex_checkpoint_sample_count": bool(n == EXPECTED_VNINDEX_SAMPLES),
        "expected_saved_vnindex_sample_count": EXPECTED_VNINDEX_SAMPLES,
        "development_oos_samples": total_oos,
        "development_oos_fraction": [0.50, 0.90],
        "development_oos_start": str(eval_times.iloc[0]),
        "development_oos_end": str(eval_times.iloc[-1]),
        "frozen_final_10_percent": "not evaluated; the selector uses the saved VNINDEX development window (50%-90%) before the source external-audit cutoff",
        "vnindex_native_candidate": {
            **VNINDEX_CANDIDATE,
            "source_state_sha": VNINDEX_SOURCE_STATE_SHA,
            "source_optimizer_code_sha": VNINDEX_SOURCE_CODE_SHA,
        },
        "reverse_native_rule": {
            "id": "OD_vol_normal_price",
            "original_equation": "event * sign(ret_1)",
            "event": "volume_z_20 > 2 and abs(bb_z_20) < 1",
            "combination_side": "invert original score direction",
            "source_report_sha": REVERSE_REPORT_SHA,
            "source_feature_builder_sha": REVERSE_FEATURES_SHA,
            "source_rule_sha": REVERSE_RULE_SHA,
        },
        "vnindex_calibration_thresholds": calibration_thresholds,
        "vnindex_calibration_reports": calibration_reports,
        "inference_latency_ms_per_prediction": latency,
        "latency_scope": "single-row in-process VNINDEX model inference only; excludes feed, bar finalization, network and broker",
        "router_diagnostics": router_diagnostics,
        "workflow_results": results,
        "fold_results": fold_results,
        "paired_comparisons_vs_vnindex": paired,
        "promotion_gates": gates,
        "limitations": [
            "This uses the exact saved VNINDEX ExtraTrees candidate and the exact selected REVERSE OD_vol_normal_price rule, not the complete dynamic REVERSE hybrid pipeline.",
            "The Reverse signal is sparse; its selector opportunity is limited to timestamps where both the Reverse rule and VNINDEX policy are active.",
            "The OOS folds reproduce the VNINDEX pre-external-audit development window. Earlier COMBINE experiments inspected the full historical period, so this is exploratory evidence only and not a pristine independent holdout.",
            "The optimizer's final 10% is excluded from this selector run, but must not be called pristine after earlier full-history COMBINE experiments.",
            "OHLCV returns and 2 bps costs are approximations; no bid/ask, order book, slippage, or broker fills are available.",
            "A positive relative improvement does not automatically imply profitability; a selector is not promoted unless all predeclared gates pass.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "selector_benchmark.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(results).to_csv(output / "selector_benchmark.csv", index=False)
    pd.DataFrame(fold_results).to_csv(output / "selector_folds.csv", index=False)
    pd.DataFrame(paired).to_csv(output / "selector_paired_comparisons.csv", index=False)
    pd.DataFrame({
        "timestamp": eval_times,
        "actual_next_bar_return": eval_returns,
        "vnindex_probability_up": eval_base_probability,
        "vnindex_direction": eval_base_dir,
        "vnindex_active": eval_base_active.astype(int),
        "reverse_inverted_direction": eval_reverse_dir,
        "reverse_active": eval_reverse_active.astype(int),
        "reverse_volume_z20": reverse_volume_z20[oos_indices],
        "reverse_bb_z20": reverse_bb_z20[oos_indices],
        **{f"direction_{name}": direction for name, (direction, _) in strategies.items()},
        **{f"active_{name}": active.astype(int) for name, (_, active) in strategies.items()},
    }).to_csv(output / "selector_predictions.csv", index=False)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    result = run(args.data, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
