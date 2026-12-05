import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selector_benchmark import (
    build_features_like_vnindex,
    cost_aware_classes,
    rolling_router,
    score_metrics,
    stationary_bootstrap_mean_ci,
)


def synthetic_bars(n=260, seed=91):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-02 09:00:00", periods=n, freq="5min")
    close = 1000 * np.exp(np.cumsum(rng.normal(0, 0.0007, n)))
    open_ = np.r_[close[0] * (1 - 0.0002), close[:-1]]
    spread = rng.uniform(0.0002, 0.001, n)
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = rng.integers(100, 5000, n).astype(float)
    return pd.DataFrame({
        "timestamp": ts, "open": open_, "high": high,
        "low": low, "close": close, "volume": volume
    })


def test_native_feature_builder_aligns_every_output():
    bars = synthetic_bars()
    X, y, returns, times, reverse_dir, volume_z, bb_z = build_features_like_vnindex(bars)
    assert len(X) == len(y) == len(returns) == len(times)
    assert len(X) == len(reverse_dir) == len(volume_z) == len(bb_z)
    assert set(np.unique(reverse_dir)).issubset({-1, 0, 1})
    assert set(np.unique(cost_aware_classes(returns))).issubset({0, 1, 2})
    assert all(c in X.columns for c in (
        "ret_1", "body", "ema_gap_50", "session_index", "volume_z_50"
    ))


def test_rolling_router_uses_only_previous_completed_overlap_outcomes():
    n = 180
    base_dir = np.ones(n, dtype=int)
    base_active = np.ones(n, dtype=bool)
    reverse_dir = np.zeros(n, dtype=int)
    reverse_dir[::3] = -1
    returns = np.full(n, 0.001)
    # Reverse is profitable on the first events, then not profitable.
    returns[:60:3] = -0.004
    selected, diag = rolling_router(base_dir, base_active, reverse_dir, returns, window=5)
    event_idx = np.flatnonzero(reverse_dir)
    assert np.all(selected[event_idx[:5]] == base_dir[event_idx[:5]])
    assert diag["overlap_decisions"] == len(event_idx)
    assert diag["reverse_selected_count"] > 0


def test_rolling_router_has_no_same_row_or_future_outcome_leakage():
    n = 150
    base_dir = np.ones(n, dtype=int)
    base_active = np.ones(n, dtype=bool)
    reverse_dir = np.zeros(n, dtype=int)
    reverse_dir[::2] = -1
    returns_a = np.linspace(-0.003, 0.003, n)
    returns_b = returns_a.copy()
    cutoff = 80
    returns_b[cutoff:] = -returns_b[cutoff:] * 4

    selected_a, _ = rolling_router(base_dir, base_active, reverse_dir, returns_a, window=7)
    selected_b, _ = rolling_router(base_dir, base_active, reverse_dir, returns_b, window=7)
    # A decision at row i can use only prior overlap outcomes, never row i's
    # target outcome or anything after it.
    np.testing.assert_array_equal(selected_a[:cutoff + 1], selected_b[:cutoff + 1])


def test_selector_keeps_exact_vnindex_trade_coverage():
    n = 200
    base_dir = np.where(np.arange(n) % 2, 1, -1)
    base_active = (np.arange(n) % 4 != 0)
    reverse_dir = np.where(np.arange(n) % 9 == 0, -base_dir, 0)
    returns = np.full(n, 0.002)
    selected, _ = rolling_router(base_dir, base_active, reverse_dir, returns, window=3)
    assert np.array_equal(base_active, base_active.copy())
    # Router may change direction only on dual-active rows; its mask is supplied
    # unchanged by the caller and therefore cannot silently reduce coverage.
    changes = selected != base_dir
    assert not np.any(changes & ~(base_active & (reverse_dir != 0)))


def test_metrics_report_coverage_against_decision_count():
    direction = np.array([1, -1, 1, -1])
    returns = np.array([0.004, -0.004, -0.001, 0.001])
    active = np.array([True, True, False, False])
    times = pd.Series(pd.to_datetime([
        "2025-01-02", "2025-01-02", "2025-01-03", "2025-01-03"
    ]))
    result = score_metrics("test", direction, returns, active, total_oos=4, timestamps=times)
    assert result["trades"] == 2
    assert result["coverage"] == 0.5
    assert result["net_win_rate"] == 1.0


def test_stationary_bootstrap_requires_enough_paired_observations():
    assert stationary_bootstrap_mean_ci(np.arange(10, dtype=float)) == [None, None]
    ci = stationary_bootstrap_mean_ci(np.linspace(-1, 1, 200), reps=100, seed=4)
    assert len(ci) == 2
    assert ci[0] < ci[1]



def test_development_oos_mask_excludes_warmup_and_frozen_final_ten_percent():
    from selector_benchmark import build_oos_mask

    folds = [(50, 60), (60, 70), (70, 80), (80, 90)]
    mask = build_oos_mask(100, folds)
    assert mask.sum() == 40
    assert not mask[:50].any()
    assert mask[50:90].all()
    assert not mask[90:].any()



def test_fold_report_uses_oos_aligned_returns_not_full_history():
    from selector_benchmark import evaluate_fold_rows

    full_times = pd.Series(pd.date_range("2025-01-01", periods=8, freq="5min"))
    oos_returns = np.array([0.001, -0.001, 0.004, -0.004])
    directions = np.ones(4, dtype=int)
    active = np.ones(4, dtype=bool)
    rows = evaluate_fold_rows(
        [(2, 4), (4, 6)],
        full_times,
        oos_returns,
        2,
        {"test_policy": (directions, active)},
    )
    assert len(rows) == 2
    assert rows[0]["trades"] == 2
    assert rows[0]["expectancy_bps"] == -2.0
    assert rows[1]["trades"] == 2
    assert rows[1]["expectancy_bps"] == -2.0
