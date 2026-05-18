# Statistical Arbitrage Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a vectorized backtesting engine for pairs trading, featuring Python-based cointegration testing and C++ based latency-sensitive signal generation.

**Architecture:** A Python orchestration layer fetches data and performs initial statistical checks. A C++ module (bound via pybind11) computes the z-score spread and trading signals for low latency. Finally, the Python backtester applies transaction costs and visualizes the performance.

**Tech Stack:** Python, C++, pybind11, pandas, NumPy, statsmodels, yfinance, pytest.

---

### Task 1: Project Setup and Data Fetching Module

**Files:**
- Create: `requirements.txt`
- Create: `src/data/__init__.py`
- Create: `src/data/fetcher.py`
- Create: `tests/data/test_fetcher.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/data/test_fetcher.py
import pandas as pd
from src.data.fetcher import fetch_pair_data

def test_fetch_pair_data(mocker):
    # Mock yfinance download
    mock_data = pd.DataFrame({
        ('Adj Close', 'PEP'): [100, 101, 102],
        ('Adj Close', 'KO'): [50, 51, 52]
    }, index=pd.date_range("2023-01-01", periods=3))
    
    mocker.patch('yfinance.download', return_value=mock_data)
    
    df = fetch_pair_data('PEP', 'KO', '2023-01-01', '2023-01-03')
    assert 'PEP' in df.columns
    assert 'KO' in df.columns
    assert len(df) == 3
    assert df['PEP'].iloc[0] == 100
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/data/test_fetcher.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'src')

- [ ] **Step 3: Write minimal implementation & dependencies**

Create `requirements.txt`:
```txt
pandas
numpy
statsmodels
yfinance
pytest
pytest-mock
pybind11
matplotlib
```

Create `src/data/__init__.py` (empty file)

Create `src/data/fetcher.py`:
```python
import yfinance as yf
import pandas as pd

def fetch_pair_data(ticker1: str, ticker2: str, start_date: str, end_date: str) -> pd.DataFrame:
    data = yf.download([ticker1, ticker2], start=start_date, end=end_date)
    if isinstance(data.columns, pd.MultiIndex):
        df = data['Adj Close'].copy()
    else:
        df = pd.DataFrame()
    return df
```

- [ ] **Step 4: Install reqs and Run test**

Run: `pip install -r requirements.txt && pytest tests/data/test_fetcher.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git init
git add requirements.txt src/data tests/data
git commit -m "feat: add data fetcher module and requirements"
```

### Task 2: Cointegration Testing Module

**Files:**
- Create: `src/stats/__init__.py`
- Create: `src/stats/cointegration.py`
- Create: `tests/stats/test_cointegration.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/stats/test_cointegration.py
import pandas as pd
import numpy as np
from src.stats.cointegration import test_cointegration

def test_cointegration_positive():
    np.random.seed(42)
    x = np.random.normal(0, 1, 100)
    y = x + np.random.normal(0, 0.1, 100)
    
    is_coint, p_value = test_cointegration(pd.Series(x), pd.Series(y))
    assert is_coint == True
    assert p_value < 0.05
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/stats/test_cointegration.py -v`
Expected: FAIL (ModuleNotFoundError)

- [ ] **Step 3: Write minimal implementation**

Create `src/stats/__init__.py` (empty file)

Create `src/stats/cointegration.py`:
```python
import pandas as pd
import statsmodels.tsa.stattools as ts

def test_cointegration(series1: pd.Series, series2: pd.Series, significance: float = 0.05):
    """Returns (is_cointegrated, p_value) using Engle-Granger test."""
    score, p_value, _ = ts.coint(series1, series2)
    return p_value < significance, p_value
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/stats/test_cointegration.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/stats tests/stats
git commit -m "feat: add cointegration test module"
```

### Task 3: C++ Signal Generation Engine

**Files:**
- Create: `src/cpp/signals.cpp`
- Create: `setup.py`
- Create: `tests/cpp/test_signals.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/cpp/test_signals.py
import numpy as np
from statarb_cpp import compute_signals

def test_compute_signals():
    spread = np.array([0.0, 1.0, 2.0, 3.0, -1.0, -2.0, -3.0], dtype=np.float64)
    # window=3, entry_z=1.5, exit_z=0.5
    signals = compute_signals(spread, 3, 1.5, 0.5)
    
    assert len(signals) == len(spread)
    assert signals.dtype == np.int32
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/cpp/test_signals.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'statarb_cpp')

- [ ] **Step 3: Write minimal implementation**

Create `setup.py`:
```python
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension("statarb_cpp",
        ["src/cpp/signals.cpp"],
    ),
]

setup(
    name="statarb_cpp",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
```

Create `src/cpp/signals.cpp`:
```cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>

namespace py = pybind11;

py::array_t<int> compute_signals(py::array_t<double> spread, int window, double entry_z, double exit_z) {
    py::buffer_info buf = spread.request();
    double *ptr = static_cast<double *>(buf.ptr);
    size_t size = buf.size;

    auto result = py::array_t<int>(size);
    py::buffer_info res_buf = result.request();
    int *res_ptr = static_cast<int *>(res_buf.ptr);

    int position = 0;

    for (size_t i = 0; i < size; i++) {
        if (i < (size_t)window - 1) {
            res_ptr[i] = 0;
            continue;
        }

        double sum = 0.0;
        for (size_t j = i - window + 1; j <= i; j++) {
            sum += ptr[j];
        }
        double mean = sum / window;

        double var_sum = 0.0;
        for (size_t j = i - window + 1; j <= i; j++) {
            var_sum += (ptr[j] - mean) * (ptr[j] - mean);
        }
        double stddev = std::sqrt(var_sum / window);
        
        double z_score = (stddev == 0) ? 0 : (ptr[i] - mean) / stddev;

        if (position == 0) {
            if (z_score > entry_z) position = -1; // short spread
            else if (z_score < -entry_z) position = 1; // long spread
        } else if (position == -1 && z_score < exit_z) {
            position = 0; // exit
        } else if (position == 1 && z_score > -exit_z) {
            position = 0; // exit
        }

        res_ptr[i] = position;
    }

    return result;
}

PYBIND11_MODULE(statarb_cpp, m) {
    m.def("compute_signals", &compute_signals, "Compute z-score trading signals");
}
```

- [ ] **Step 4: Build extension and run test**

Run: `pip install -e . && pytest tests/cpp/test_signals.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cpp setup.py tests/cpp
git commit -m "feat: add c++ signal generation engine"
```

### Task 4: Vectorized Backtester Engine

**Files:**
- Create: `src/backtest/__init__.py`
- Create: `src/backtest/engine.py`
- Create: `tests/backtest/test_engine.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/backtest/test_engine.py
import pandas as pd
import numpy as np
from src.backtest.engine import run_backtest

def test_run_backtest():
    prices_a = np.array([100.0, 101.0, 102.0, 100.0, 98.0, 99.0])
    prices_b = np.array([50.0, 50.0, 50.0, 50.0, 50.0, 50.0])
    
    df = pd.DataFrame({'A': prices_a, 'B': prices_b}, index=pd.date_range("2023-01-01", periods=6))
    
    results = run_backtest(df, 'A', 'B', window=3, entry_z=1.0, exit_z=0.0)
    
    assert 'cumulative_return' in results
    assert 'sharpe_ratio' in results
    assert 'strategy_returns' in results
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/backtest/test_engine.py -v`
Expected: FAIL

- [ ] **Step 3: Write minimal implementation**

Create `src/backtest/__init__.py` (empty file)

Create `src/backtest/engine.py`:
```python
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statarb_cpp import compute_signals

def run_backtest(df: pd.DataFrame, asset_y: str, asset_x: str, window: int=20, entry_z: float=2.0, exit_z: float=0.0):
    y = df[asset_y].values
    x = df[asset_x].values
    
    # Static hedge ratio using OLS
    model = sm.OLS(y, sm.add_constant(x)).fit()
    hedge_ratio = model.params.iloc[1]
    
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/backtest/test_engine.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/backtest tests/backtest
git commit -m "feat: add vectorized backtest engine"
```

### Task 5: Integration Script

**Files:**
- Create: `main.py`

- [ ] **Step 1: Write integration script**

Create `main.py`:
```python
import matplotlib.pyplot as plt
from src.data.fetcher import fetch_pair_data
from src.stats.cointegration import test_cointegration
from src.backtest.engine import run_backtest

def main():
    ticker1 = "KO"
    ticker2 = "PEP"
    print(f"Fetching data for {ticker1} and {ticker2}...")
    
    df = fetch_pair_data(ticker1, ticker2, "2020-01-01", "2023-01-01")
    if df.empty:
        print("Failed to fetch data.")
        return
        
    df.dropna(inplace=True)
    
    is_coint, p_val = test_cointegration(df[ticker1], df[ticker2])
    print(f"Cointegration p-value: {p_val:.4f} - {'Cointegrated' if is_coint else 'Not Cointegrated'}")
    
    print("Running C++ accelerated backtest...")
    results = run_backtest(df, ticker1, ticker2, window=20, entry_z=2.0, exit_z=0.5)
    
    print(f"Cumulative Return: {results['cumulative_return']*100:.2f}%")
    print(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
    
    plt.figure(figsize=(10,6))
    plt.plot((1 + results['strategy_returns']).cumprod(), label='Strategy Returns')
    plt.title(f'Statistical Arbitrage Backtest: {ticker1} vs {ticker2}')
    plt.legend()
    plt.savefig('backtest_results.png')
    print("Saved plot to backtest_results.png")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Execute script**

Run: `python main.py`
Expected: Outputs cointegration stats, backtest metrics, and saves `backtest_results.png`.

- [ ] **Step 3: Commit**

```bash
git add main.py
git commit -m "feat: add main integration script"
```
