# COMBINE — native VN30F1M predictor selector

COMBINE is a separate research and decision layer. It does not modify either
`tvu990034-create/vnindex` or `tvu990034-create/reverse`.

## Decision contract

- Instrument: VN30F1M, 5-minute bars.
- Decision: immediately after a completed bar `t`.
- Target: next contiguous 5-minute bar's open-to-close return.
- Entry/exit assumption: next bar open to next bar close.
- A new prediction decision is made on every eligible completed bar. A strategy
  may abstain from placing a trade; it must not fabricate a signal.
- Historical cost assumption: 2 bps round trip. OHLCV bars do not represent
  executable bid/ask fills.

## Architecture: independent signals, selector only

The two source predictors are never retrained as one blended model.

1. **VNINDEX leg:** reproduces the saved ExtraTrees cost-aware three-class
   candidate from the pinned `research/vn30f1m-advanced-equations` checkpoint:
   candidate `0b2ee64be181aeac`, iteration 1308, 350 trees, max depth 10,
   minimum leaf 25, balanced class weights, and its original 50%-minimum
   coverage calibration policy.
2. **REVERSE leg:** reproduces the exact selected
   `OD_vol_normal_price` rule from `reverse/src/reverse/worst_predictor/outdated.py`:
   `volume_z_20 > 2` and `abs(bb_z_20) < 1`, with the original score
   `event * sign(ret_1)`; COMBINE uses the direction inversion.
3. **Selector:** keeps VNINDEX as the default. It may choose the inverted
   REVERSE direction only when both systems emit a tradeable signal. The
   rolling selectors compare each model's previous completed net outcomes on
   overlapping signals. They never use the current or future outcome to choose
   the current direction.

The current REVERSE rule is sparse. When it does not signal, it cannot be used
as a competing trade direction. This experiment therefore reports its standalone
signals separately and uses matched VNINDEX trade timestamps for the primary
selector comparison.

## Selector strategies tested

- VNINDEX original calibrated policy (baseline).
- REVERSE selected rule inverted (standalone).
- Always use REVERSE on overlapping trade timestamps.
- Causal rolling selector using the previous 10, 25, or 50 overlapping signals.
- REVERSE priority as an additional trade when VNINDEX abstains (diagnostic;
  coverage differs and it is not a matched comparison).

All matched selectors retain exactly the same trade timestamps as VNINDEX.
A selector cannot look better merely by trading fewer observations.

## Promotion gate

A selector is **not** promoted because of a higher point estimate alone.
Before it can be considered for a paper-trading test, it must:

- preserve VNINDEX coverage exactly;
- make at least 100 genuine direction switches to REVERSE;
- have a positive paired net-return improvement with a positive lower bound
  from a stationary block-bootstrap 95% interval;
- improve expectancy in at least 3 of the 4 chronological folds;
- achieve positive net expectancy and profit factor above 1.

Passing these historical criteria would still not authorize live trading.
A future independent forward or untouched holdout audit is required.

## Validation and limitations

- Four expanding chronological development folds, covering observations 50%-90%.
- Each model fit uses only earlier observations; the calibration partition is
  separated from fitting and validation by the original one-row purge.
- Cost-aware labels and VNINDEX threshold selection follow its source optimizer.
- REVERSE score and inversion follow its source rule and direction functions.
- Reports include net win rate, Wilson interval, profit factor, expectancy,
  coverage, trade count, paired improvement, block-bootstrap interval,
  per-fold performance and inference latency.
- The final 10% is not evaluated by this selector experiment.
- **Important:** earlier COMBINE proxy experiments inspected the full historical
  period, so the current selector results are exploratory, not a pristine
  independent holdout. A clean new audit needs fresh market observations.
- This reproduces the saved VNINDEX candidate and the selected REVERSE rule,
  not every candidate or the entire dynamic REVERSE hybrid pipeline.
- No bid/ask, order book, slippage, broker fills or live data feed are included.
- No automatic orders are sent.

## Run locally

```bash
pip install -r requirements.txt
pip install pytest
pytest -q
python -m selector_benchmark --data data/VN30F1M_5m.csv --output reports
```

## Live decision service

A live service is not included. It will need a verified market-data feed,
bar-finalization and timestamp checks, contract-roll mapping, a sub-second
inference path, alerting and separate paper-trading validation. The selector
must output the chosen direction, chosen source, both underlying signals,
confidence, timestamp, and next-bar horizon; it must abstain when neither source
has a valid trade signal.
