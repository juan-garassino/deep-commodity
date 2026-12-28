#!/usr/bin/env python
"""Walk-forward SHIP / NO-SHIP gate for the learned portfolio blend. SHADOW ONLY.

Loads the same bars, funding and macro regime as tools/backtest_portfolios.py,
trains the softmax blend policy on an expanding window, scores it on unseen
blocks against every fixed portfolio, and writes a report plus the currently
proposed weights to data/reports/. It never calls a broker and never places an
order; the proposed weights are a research signal.

Exit code: 0 = SHIP, 1 = NO-SHIP, 2 = not enough data.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepCommodity.portfolio import load_funding, load_prices, load_regime  # noqa: E402
from deepCommodity.portfolio.blend_policy import (  # noqa: E402
    BlendPolicy, arm_returns, make_dataset, ship_gate, walk_forward,
)
from deepCommodity.portfolio.portfolios import load_portfolios  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--symbols", help="override universe (comma-separated)")
    p.add_argument("--bars-dir", default=str(ROOT / "data" / "bars"))
    p.add_argument("--funding-dir", default=str(ROOT / "data" / "funding"))
    p.add_argument("--macro", default=str(ROOT / "data" / "macro" / "features.csv"))
    p.add_argument("--report-dir", default=str(ROOT / "data" / "reports"))
    p.add_argument("--period", type=int, default=7, help="days between decisions")
    p.add_argument("--min-train", type=int, default=104, help="periods before the first test block")
    p.add_argument("--test-block", type=int, default=13, help="periods per test block")
    p.add_argument("--market", default="BTC", help="symbol used for market-state features")
    args = p.parse_args()

    if args.symbols:
        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    else:
        from deepCommodity.universe import Universe
        syms = sorted(Universe.load().all_crypto_symbols())

    prices = load_prices(syms, Path(args.bars_dir))
    funding = load_funding(prices.columns, Path(args.funding_dir), prices.index)
    regime = load_regime(Path(args.macro), prices.index)
    daily = arm_returns(prices, funding, regime, load_portfolios())
    market = prices[args.market] if args.market in prices else prices.iloc[:, 0]
    X, R = make_dataset(daily, market.ffill(), funding.mean(axis=1), regime, period=args.period)

    try:
        result = walk_forward(X, R, min_train=args.min_train, test_block=args.test_block)
    except ValueError as e:
        print(json.dumps({"verdict": "NO-DATA", "error": str(e)}))
        return 2
    gate = ship_gate(result)
    proposed = BlendPolicy().fit(X.to_numpy(), R.to_numpy()).weights(X.to_numpy()[-1:])[0]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "shadow": True,
        "universe": list(prices.columns),
        "span": [str(prices.index.min().date()), str(prices.index.max().date())],
        "out_of_sample_periods": result["n_periods"], "period_days": args.period,
        "gate": gate,
        "stats": {k: {m: round(v, 4) for m, v in s.items()} for k, s in result["stats"].items()},
        "folds": result["folds"],
        "mean_weights_out_of_sample": result["weights"].mean().round(3).to_dict(),
        "proposed_weights": {"as_of": str(X.index[-1].date()),
                             **{a: round(float(w), 3) for a, w in zip(R.columns, proposed)}},
    }
    rep_dir = Path(args.report_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "blend_policy.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if gate["verdict"] == "SHIP" else 1


if __name__ == "__main__":
    sys.exit(main())
