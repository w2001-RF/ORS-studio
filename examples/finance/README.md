# Finance examples: Casablanca Stock Exchange

One OR Studio model per use case of operations research in market finance, built on the same illustrative
Casablanca data (12 stocks of the MASI, a Treasury bond fund, MAD/EUR/USD/GBP quotes).

> All prices, expected returns, volatilities, betas and FX rates are **illustrative**. Replace them in
> `build_finance.py` with today's quotes (casablanca-bourse.com, Bank Al-Maghrib) and your own estimates.
> These are decision-support examples, not investment advice.

```bash
python examples/finance/build_finance.py        # writes the six JSON models below
python examples/finance/run_all.py              # solves them and prints the decisions
python cli.py run integer_programming examples/finance/risk_cvar_rebalancing.json   # one model, live progress
python examples/finance/binomial_option.py      # option pricing (standalone script)
```

## Use cases

| Area | Financial goal | OR technique | File | Solver |
|---|---|---|---|---|
| Portfolio allocation | Minimum-variance mix of stocks and bonds for a target return, with stock and sector caps | Quadratic programming (Markowitz) | `allocation_markowitz.json` | `nonlinear_programming` |
| Portfolio allocation | The same with "hold 3 to 4 stocks only" (non-convex cardinality rule) | Metaheuristic (genetic algorithm) | `allocation_cardinality_ga.json` | `genetic_algorithm` |
| Order execution | Sell 10,000 ATW shares in one session with minimum slippage, at most 25% of each half-hour's volume | Discrete-time optimal control (Almgren-Chriss), VWAP/TWAP benchmark | `execution_vwap.json` | `nonlinear_programming` |
| Arbitrage | Best MAD → currencies → MAD round trip after bid/ask spreads | Linear programming | `arbitrage_lp.json` | `linear_programming` |
| Arbitrage | Detect the same opportunity as a negative cycle in the `-ln(rate)` graph | Graph theory (Bellman-Ford shortest paths) | `arbitrage_detect.json` | `shortest_path` |
| Risk management | Shares to buy or sell now, maximising expected value at a 3-month horizon, with the 95% CVaR of the loss capped at 10% | Monte-Carlo simulation + CVaR linear optimisation (Rockafellar-Uryasev) | `risk_cvar_rebalancing.json` | `integer_programming` |
| Derivative pricing | Fair price of a European and an American put on ATW | Binomial tree (dynamic programming), Black-Scholes, Monte-Carlo on geometric Brownian motion | `binomial_option.py` | standalone script |

## Reading the results

- **Markowitz:** `w_x` is the share of the portfolio in asset `x`. To trace the efficient frontier, re-run
  `markowitz(target=...)` with several targets.
- **Cardinality:** a weight is `a_x · z_x / Σ a·z`. `run_all.py` normalises them for you. The genetic algorithm
  returns a good solution (`feasible`), not a proven optimum.
- **Execution:**
  - `x_k` is the number of shares sold in each half-hour slot.
  - A higher `risk_aversion` sells more early in the session. A lower one moves the plan towards VWAP.
  - Each `vwap_slice` field gives the VWAP volume to compare with.
- **Arbitrage:** an LP objective of 0, or a `shortest_path` status other than `unbounded`, means there is no
  arbitrage. The sample quotes contain a deliberate EUR/USD mispricing.
- **CVaR rebalancing:**
  - `buy_x`, `sell_x` and `hold_x` are whole numbers of shares.
  - `var` is the 95% VaR at the optimum.
  - Every trade pays 0.6% in fees. On a one-month horizon the expected gain is smaller than the buying fee, so the
    model never buys. That is why the horizon is 3 months.

## Known limits and how these models handle them

| Limit | Effect | How it is handled here |
|---|---|---|
| **Sensitivity to inputs** | A small error in the expected returns can swing the Markowitz weights. | Stock and sector caps; one-factor covariance instead of a noisy sample estimate. Re-run with other targets or seeds to check stability. |
| **Normality assumption** | Normal returns underestimate crashes ("black swans"). | The CVaR scenarios use a fat-tailed Student-t market factor (4 degrees of freedom) plus 1% crash scenarios at −20%. CVaR measures the size of the tail, not only its threshold. |
| **Transaction costs and liquidity** | A theoretical model can recommend frequent rebalancing that fees or a thin order book would wipe out. | 0.6% fee per side in the CVaR model, whole shares, a participation cap and a market-impact cost in the execution model, and a spread on every FX quote. |
