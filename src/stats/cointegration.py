import pandas as pd
import statsmodels.tsa.stattools as ts

def check_cointegration(series1: pd.Series, series2: pd.Series, significance: float = 0.05):
    """Returns (is_cointegrated, p_value) using Engle-Granger test."""
    score, p_value, _ = ts.coint(series1, series2)
    return p_value < significance, p_value
