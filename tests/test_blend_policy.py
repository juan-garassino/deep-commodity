"""Shadow blend policy: mini training, walk-forward honesty, and the SHIP gate."""
import numpy as np
import pandas as pd
import pytest

from deepCommodity.portfolio.blend_policy import (
    CASH, BlendPolicy, make_dataset, ship_gate, walk_forward,
)


def _world(n=400, signal=True, seed=0):
    """Weekly world with two portfolios. With ``signal`` a visible feature says which one pays."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-07", periods=n, freq="W")
    state = np.sign(np.sin(np.arange(n) / 9.0) + rng.normal(0, 0.3, n))
    edge = 0.012 * state if signal else np.zeros(n)
    R = pd.DataFrame({"trend": 0.001 + edge + rng.normal(0, 0.01, n),
                      "carry": 0.001 - edge + rng.normal(0, 0.01, n),
                      CASH: 0.0}, index=idx)
    X = pd.DataFrame({"state": state, "noise": rng.normal(size=n)}, index=idx)
    return X, R


def test_mini_training_learns_which_portfolio_pays():
    X, R = _world()
    policy = BlendPolicy(l2=0.01).fit(X[:300], R[:300])
    assert policy.train_loss_ < policy.train_loss_start_          # the objective improved
    W = policy.weights(X[300:])
    up = (X["state"][300:] > 0).to_numpy()
    assert W[up, 0].mean() > 0.7 and W[~up, 1].mean() > 0.7       # it follows the signal
    earned = (W * R[300:].to_numpy()).sum(1).mean()
    assert earned > 2 * R[300:].mean().max()                       # and beats any fixed choice
    assert np.allclose(W.sum(1), 1.0) and (W >= 0).all()


def test_gate_ships_a_real_edge_and_refuses_noise():
    with_edge = ship_gate(walk_forward(*_world(signal=True), policy=BlendPolicy(l2=0.01)))
    assert with_edge["verdict"] == "SHIP"
    verdicts = [ship_gate(walk_forward(*_world(signal=False, seed=s)))["verdict"] for s in range(5)]
    assert verdicts.count("NO-SHIP") >= 4


def test_walk_forward_never_trains_on_the_test_block():
    X, R = _world()
    tampered = R.copy()
    tampered.iloc[250:] *= -50.0   # wreck everything from period 250 on
    a = walk_forward(X, R, min_train=104, test_block=13)["weights"]
    b = walk_forward(X, tampered, min_train=104, test_block=13)["weights"]
    first_block_after = a.index[a.index >= X.index[250]][0]
    pd.testing.assert_frame_equal(a[a.index <= first_block_after].iloc[:-1],
                                  b[b.index <= first_block_after].iloc[:-1])


def test_dataset_features_use_only_the_past_and_rewards_only_the_future():
    rng = np.random.default_rng(1)
    days = pd.date_range("2020-01-01", periods=400, freq="D")
    daily = pd.DataFrame({"a": rng.normal(0.001, 0.02, 400), CASH: 0.0}, index=days)
    market = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.03, 400)), index=days)
    X, R = make_dataset(daily, market, period=7)
    t = X.index[20]
    later = daily.copy(); later.loc[later.index > t, "a"] = 9.0
    market2 = market.copy(); market2[market2.index > t] = 1e9
    X2, _ = make_dataset(later, market2, period=7)
    pd.testing.assert_series_equal(X.loc[t], X2.loc[t])
    nxt = daily["a"][(daily.index > t)][:7]
    assert R.loc[t, "a"] == pytest.approx(np.prod(1 + nxt) - 1)
    assert (R[CASH] == 0).all()


def test_backtest_can_return_its_daily_series():
    from deepCommodity.portfolio import backtest
    from deepCommodity.portfolio.portfolios import Costs, PortfolioCfg

    rng = np.random.default_rng(0)
    idx = pd.date_range("2022-01-01", periods=120, freq="D")
    rets = pd.DataFrame(rng.normal(0, 0.02, (120, 3)), index=idx, columns=list("ABC"))
    w = pd.DataFrame(1 / 3, index=idx, columns=list("ABC"))
    zero = w * 0.0
    cfg = PortfolioCfg(name="t", blend={}, max_gross=1.0, max_name=0.5, vol_target=0.5,
                       de_lever_dd=-0.5, halt_dd=-0.9)
    plain = backtest.run(w, zero, rets, zero, cfg, Costs())
    full = backtest.run(w, zero, rets, zero, cfg, Costs(), return_series=True)
    series = full.pop("daily_returns")
    assert full == plain and len(series) == 119 and series.index[0] == idx[1]
