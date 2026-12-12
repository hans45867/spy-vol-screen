"""volarb: volatility screening and cost-sensitivity tool for SPY options.

The package screens listed SPY options for implied volatility that diverges from a
realized-volatility benchmark, estimates the trading cost of each candidate, and runs a
*scenario simulation* of delta-hedged positions under declared assumptions. The
simulation is not a causal historical backtest: contracts and implied volatility come
from a single later snapshot (see README, "Financial scope").
"""

__version__ = "2.0.0"
