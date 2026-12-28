"""A learned allocation across the named risk portfolios. RESEARCH / SHADOW ONLY.

Nothing here can place an order. The output is a proposed set of weights over
the portfolios in ``portfolios.yaml`` (plus cash), scored by a walk-forward
backtest and a SHIP / NO-SHIP gate. Any use beyond a report has to go through
``guardrails.preflight`` like every other order.

The policy is a softmax over portfolios, linear in a handful of state features
(each portfolio's recent return and volatility, market volatility, momentum,
funding, macro regime). It is trained to maximise the mean log return of the
mixture minus a cost on changing weights. Because the backtest reveals what
every portfolio would have earned, training uses all of them at each step
rather than only the one chosen: the full-information version of a contextual
bandit, which wastes none of the few hundred weekly samples.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

PERIODS_PER_YEAR = 52
CASH = "cash"


def arm_returns(prices: pd.DataFrame, funding: pd.DataFrame, regime: pd.Series, book) -> pd.DataFrame:
    """Daily net returns of every named portfolio (after costs and risk overlay), plus cash."""
    from deepCommodity.portfolio import backtest, signals, sleeves
    from deepCommodity.portfolio.portfolios import build_weights

    rets = prices.pct_change()
    xs_w = sleeves.xs_weights(signals.xs_score(prices))
    carry_w = sleeves.carry_weights(signals.carry_score(funding))
    dir_w = sleeves.dir_weights(regime, prices.columns)
    out = {}
    for name, cfg in book.cfgs.items():
        pw, cw = build_weights(cfg, xs_w, carry_w, dir_w)
        result = backtest.run(pw, cw, rets, funding, cfg, book.costs, return_series=True)
        if "daily_returns" in result:
            out[name] = result["daily_returns"]
    frame = pd.DataFrame(out)
    frame[CASH] = 0.0
    return frame


def make_dataset(
    daily: pd.DataFrame,
    market: pd.Series,
    funding: pd.Series | None = None,
    regime: pd.Series | None = None,
    period: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decision-time features and the return each portfolio earns over the next period.

    ``daily``: date x portfolio daily returns. ``market``: a daily price series
    (BTC). A row dated ``t`` holds features from days up to and including ``t``
    and rewards from days ``t+1 .. t+period``.
    """
    feats = {}
    for arm in daily.columns:
        if arm == CASH:
            continue
        feats[f"{arm}_ret30"] = daily[arm].rolling(30).mean() * 365
        feats[f"{arm}_vol30"] = daily[arm].rolling(30).std() * np.sqrt(365)
    mret = market.pct_change()
    feats["mkt_vol20"] = mret.rolling(20).std() * np.sqrt(365)
    feats["mkt_mom30"] = market.pct_change(30)
    feats["mkt_mom7"] = market.pct_change(7)
    if funding is not None:
        feats["funding7"] = funding.rolling(7).mean() * 365
    if regime is not None:
        feats["regime"] = regime.astype(float)
    X = pd.DataFrame(feats).reindex(daily.index)

    growth = np.log1p(daily)
    ahead = growth.rolling(period).sum().shift(-period)  # days t+1 .. t+period
    reward = np.expm1(ahead)
    rows = X.index[period - 1 :: period]
    keep = X.loc[rows].notna().all(axis=1) & reward.loc[rows].notna().all(axis=1)
    rows = rows[keep.to_numpy()]
    return X.loc[rows], reward.loc[rows]


@dataclass
class BlendPolicy:
    """Softmax-linear weights over portfolios."""

    l2: float = 1.0
    switch_cost: float = 0.001  # cost per unit of weight moved between portfolios, per period
    seed: int = 0

    def fit(self, X: np.ndarray, R: np.ndarray) -> "BlendPolicy":
        X, R = np.asarray(X, float), np.asarray(R, float)
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-9
        Z = self._design(X)
        n_feat, n_arm = Z.shape[1], R.shape[1]

        def loss(theta):
            W = _softmax(Z @ theta.reshape(n_feat, n_arm))
            growth = np.log1p(np.clip((W * R).sum(1), -0.99, None)).mean()
            moved = np.abs(np.diff(W, axis=0)).sum(1).mean() if len(W) > 1 else 0.0
            return -(growth - self.switch_cost * moved) + self.l2 * np.mean(theta**2)

        start = np.zeros(n_feat * n_arm)
        best = minimize(loss, start, method="L-BFGS-B", options={"maxiter": 200})
        self.theta_ = best.x.reshape(n_feat, n_arm)
        self.train_loss_start_, self.train_loss_ = float(loss(start)), float(best.fun)
        return self

    def _design(self, X: np.ndarray) -> np.ndarray:
        Z = np.clip((np.asarray(X, float) - self.mean_) / self.std_, -5, 5)
        return np.column_stack([np.ones(len(Z)), Z])

    def weights(self, X: np.ndarray) -> np.ndarray:
        return _softmax(self._design(X) @ self.theta_)


def _softmax(a: np.ndarray) -> np.ndarray:
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


def _sharpe(r: np.ndarray) -> float:
    return float(r.mean() / (r.std() + 1e-12) * np.sqrt(PERIODS_PER_YEAR))


def _max_drawdown(r: np.ndarray) -> float:
    curve = np.cumprod(1.0 + r)
    return float((curve / np.maximum.accumulate(curve) - 1.0).min())


def walk_forward(
    X: pd.DataFrame,
    R: pd.DataFrame,
    min_train: int = 104,
    test_block: int = 13,
    policy: BlendPolicy | None = None,
) -> dict:
    """Refit on an expanding window, trade the next block, never look ahead.

    One period is left out between training and testing, because the last
    training reward overlaps the first test decision.
    """
    policy = policy or BlendPolicy()
    arms = list(R.columns)
    Xv, Rv = X.to_numpy(float), R.to_numpy(float)
    if len(Xv) < min_train + 1 + test_block:
        raise ValueError(f"need at least {min_train + 1 + test_block} periods, have {len(Xv)}")
    out_w, out_idx, folds = [], [], []
    prev = None
    start = min_train + 1
    while start < len(Xv):
        stop = min(start + test_block, len(Xv))
        policy.fit(Xv[: start - 1], Rv[: start - 1])
        W = policy.weights(Xv[start:stop])
        gross = (W * Rv[start:stop]).sum(1)
        before = np.vstack([prev if prev is not None else W[:1], W[:-1]])
        net = gross - policy.switch_cost * np.abs(W - before).sum(1)
        prev = W[-1:]
        static = {a: Rv[start:stop, i] for i, a in enumerate(arms)}
        folds.append({"start": str(X.index[start].date()), "n": stop - start,
                      "policy": float(np.prod(1 + net) - 1),
                      **{a: float(np.prod(1 + v) - 1) for a, v in static.items()}})
        out_w.append(pd.DataFrame(W, index=X.index[start:stop], columns=arms).assign(_net=net))
        out_idx.append(X.index[start:stop])
        start = stop
    weights = pd.concat(out_w)
    net = weights.pop("_net").to_numpy()
    oos = R.loc[weights.index]
    stats = {"policy": {"sharpe": _sharpe(net), "max_drawdown": _max_drawdown(net),
                        "total_return": float(np.prod(1 + net) - 1)}}
    for a in arms:
        v = oos[a].to_numpy()
        stats[a] = {"sharpe": _sharpe(v), "max_drawdown": _max_drawdown(v),
                    "total_return": float(np.prod(1 + v) - 1)}
    return {"stats": stats, "folds": folds, "weights": weights, "net": pd.Series(net, weights.index),
            "n_periods": len(net)}


def ship_gate(result: dict, sharpe_margin: float = 0.2, fold_share: float = 0.6,
              drawdown_slack: float = 1.25) -> dict:
    """SHIP only if the policy clearly beats the best fixed portfolio out of sample.

    All three must hold: Sharpe above the best fixed portfolio's by ``sharpe_margin``;
    a higher return than that portfolio in at least ``fold_share`` of the test blocks;
    a drawdown no deeper than ``drawdown_slack`` times that portfolio's.
    """
    stats = result["stats"]
    fixed = {a: s for a, s in stats.items() if a not in ("policy", CASH)}
    best = max(fixed, key=lambda a: fixed[a]["sharpe"])
    p, b = stats["policy"], fixed[best]
    wins = np.mean([f["policy"] > f[best] for f in result["folds"]])
    checks = {
        "sharpe": p["sharpe"] > b["sharpe"] + sharpe_margin,
        "folds": bool(wins >= fold_share),
        "drawdown": p["max_drawdown"] >= drawdown_slack * min(b["max_drawdown"], -1e-6),
    }
    return {"verdict": "SHIP" if all(checks.values()) else "NO-SHIP", "best_fixed": best,
            "policy_sharpe": round(p["sharpe"], 2), "best_fixed_sharpe": round(b["sharpe"], 2),
            "fold_win_share": round(float(wins), 2), "checks": checks}
