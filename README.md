# deepCommodity

An agentic quant trader. Claude Code is the agent: scheduled headless sessions ("routines") read state from markdown logs, call small Python tools that fetch data and place orders, and write their results back. The language model generates the trade ideas; code enforces the risk limits.

It trades crypto (Binance) and US equities (Alpaca, paper only). The default mode is paper. Going live takes four separate switches, all enforced in code, and a hard ceiling on the account size.

## How it decides

Every few hours the decision routine reads six signal streams (news, insider buys, 8-K filings, earnings, on-chain volume, cross-asset correlation, plus Fed-funds pricing), identifies active themes, and may open positions in three buckets:

- **Anchor**: a fixed list of large names. Needs forecast confidence of at least 0.55.
- **Theme**: second-order beneficiaries of a theme backed by at least two different kinds of evidence.
- **Hidden gem**: a small-cap scan, with a written thesis citing news.

At most three new positions a day. A separate routine manages open positions and can only close or trim.

## Safety

Every order goes through one function, `deepCommodity/guardrails/preflight.py`, which checks the halt switch, a fresh broker snapshot and all position, sector, leverage, cash and daily limits. It fails closed: if the broker cannot report state, the order is blocked.

Stop everything: `touch KILL_SWITCH` locally, or set `DC_HALT=true` in the routine environment.

## Quick start

```bash
python3 -m pip install -r requirements.txt
cp .env.sample .env            # fill in paper keys; TRADING_MODE defaults to paper
make dc-test                   # full test suite, all brokers mocked
python tools/fetch_history.py --symbols BTC,ETH,SOL --asset-class crypto --interval 1d --days 2000
python tools/backtest.py --bars-dir data/bars/
```

## Research tools

- `tools/backtest.py`: replays bars through a forecaster and the live risk gates.
- `tools/backtest_portfolios.py`: compares the named risk portfolios in `deepCommodity/portfolio/portfolios.yaml` (cross-sectional momentum, funding carry, directional), with costs.
- `tools/eval_contextual.py`: SHIP / NO-SHIP gate for the macro-contextual forecaster.
- `tools/eval_blend_policy.py`: SHIP / NO-SHIP gate for a learned weekly allocation across the named portfolios. Shadow only: it writes a report and never touches a broker.

## Where to read next

- `CLAUDE.md`: layout, every tool, the routines, the hard rules, going live.
- `AGENTIC-QUANT.md`: why it is built this way.
- `AGENT-INSTRUCTIONS.md`: the contract the routines follow.
- `PROJECT-TRADING-PLAN.md`: phases and targets.
- `deploy/README.md`: running the routines on a VPS.

This is a personal research project, not financial advice.
