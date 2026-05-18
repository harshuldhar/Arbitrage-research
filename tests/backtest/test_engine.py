import pandas as pd
import numpy as np
from src.backtest.engine import run_backtest

def test_run_backtest():
    prices_a = np.array([100.0, 101.0, 102.0, 100.0, 98.0, 99.0])
    prices_b = np.array([50.0, 51.0, 52.0, 50.0, 48.0, 49.0])
    
    df = pd.DataFrame({'A': prices_a, 'B': prices_b}, index=pd.date_range("2023-01-01", periods=6))
    
    results = run_backtest(df, 'A', 'B', window=3, entry_z=1.0, exit_z=0.0)
    
    assert 'cumulative_return' in results
    assert 'sharpe_ratio' in results
    assert 'strategy_returns' in results
