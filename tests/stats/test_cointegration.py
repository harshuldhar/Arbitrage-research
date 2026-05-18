import pandas as pd
import numpy as np
from src.stats.cointegration import check_cointegration

def test_cointegration_positive():
    np.random.seed(42)
    x = np.random.normal(0, 1, 100)
    y = x + np.random.normal(0, 0.1, 100)
    
    is_coint, p_value = check_cointegration(pd.Series(x), pd.Series(y))
    assert is_coint == True
    assert p_value < 0.05
