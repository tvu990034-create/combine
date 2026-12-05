# COMBINE — VN30F1M 5-minute decision research

COMBINE is an isolated research and decision layer. It does not modify `vnindex` or `reverse`.

## Trading horizon and timing contract

- Instrument: VN30F1M (the source files use this symbol; confirm the current contract mapping before live use).
- Decision: immediately after a **completed** 5-minute bar is received.
- Target: direction of the **next contiguous 5-minute bar's open-to-close return**.
- Entry: next bar open; exit: next bar close.
- One prediction per completed bar, not a prediction made from an unfinished bar.
- Output must be generated immediately after the bar-close event. The backtest reports inference latency; it does not prove live feed or broker latency.

## Research workflows

The benchmark script evaluates four causal workflows on identical timestamps:

1. **VNINDEX-style baseline:** causal OHLCV features + a directional model.
2. **REVERSE hard filter:** baseline direction, filtered by a predeclared reverse-style anomaly/failure feature.
3. **REVERSE soft features:** reverse-style anomaly features are added to the directional model.
4. **COMBINE stacked failure detector:** chronological out-of-fold base predictions train a separate model to estimate whether the base decision will lose; the policy abstains when estimated failure risk is high.
5. **Conditional inversion:** same failure detector, but separately evaluates reversing high-risk predictions. It is not assumed to be beneficial.

Important: this first benchmark is a **transparent common-data proxy**, not yet a reproduction of the two repositories' full autonomous search/training pipelines. It deliberately avoids importing their evolving internal state. It tests whether the proposed information flow has merit before coupling the production research code.

## Data and access

The workflow checks out:
- `tvu990034-create/vnindex`, branch `research/vn30f1m-advanced-equations`
- `tvu990034-create/reverse`, branch `main`

Set repository secret `GH_READ_TOKEN` in COMBINE with read access to both private source repositories. Without it, the workflow cannot fetch their data. The historical CSV is read from VNINDEX at `data/VN30F1M_5m.csv`.

## Run locally

```bash
pip install -r requirements.txt
python -m combine_benchmark --data data/VN30F1M_5m.csv --output reports
```

## Evaluation safeguards

- Expanding chronological walk-forward folds; no shuffled split.
- Features use data available at the completed decision bar only.
- Labels use the next contiguous bar only; gaps/session breaks are excluded.
- OOF predictions are used to train the failure detector.
- All compared policies share the same evaluation observations.
- Costs are deducted from directional returns; default round-trip cost is 2 bps.
- Reports include accuracy, net win rate, coverage, trade count, profit factor, expectancy and inference latency.
- No tuning on the final fold. Treat results as research, not a guarantee of profitability.

## Live prediction service

Live operation is not enabled by this benchmark. A live service additionally needs a verified DNSE/market-data feed, timestamp/sequence validation, contract-roll handling, broker execution integration and operational monitoring. It must emit a prediction as soon as a bar is confirmed closed, with the next-bar horizon stated explicitly.
