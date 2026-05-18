import pandas as pd
import numpy as np
import statsmodels.api as sm
from statarb_cpp import compute_signals

def run_backtest(df: pd.DataFrame, asset_y: str, asset_x: str, window: int=20, entry_z: float=2.0, exit_z: float=0.0):
    y = df[asset_y].values
    x = df[asset_x].values
    
    # Static hedge ratio using OLS
    model = sm.OLS(y, sm.add_constant(x)).fit()
    hedge_ratio = model.params[1]
    
    spread = y - hedge_ratio * x
    signals = compute_signals(spread, window, entry_z, exit_z)
    
    # Calculate daily returns
    ret_y = df[asset_y].pct_change().fillna(0)
    ret_x = df[asset_x].pct_change().fillna(0)
    
    # Portfolio return based on signals shifted by 1 day (trade next open)
    strategy_returns = signals[:-1] * (ret_y.values[1:] - hedge_ratio * ret_x.values[1:])
    strategy_returns = np.insert(strategy_returns, 0, 0)
    
    cumulative_return = np.cumprod(1 + strategy_returns) - 1
    
    sharpe = 0
    if np.std(strategy_returns) > 0:
        sharpe = np.sqrt(252) * np.mean(strategy_returns) / np.std(strategy_returns)
        
    return {
        'cumulative_return': cumulative_return[-1],
        'sharpe_ratio': sharpe,
        'signals': signals,
        'strategy_returns': strategy_returns
    }
