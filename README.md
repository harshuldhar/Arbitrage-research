# High-Performance Statistical Arbitrage Backtester (MFT/HFT)

An industry-grade **Mid-Frequency Statistical Arbitrage & Backtesting Framework** that integrates a Python-based statistical research environment with a **compiled C++ signal generation engine**. 

This system achieves latency-sensitive signal generation speeds (microsecond scale) through native Python binding, enabling high-performance historical analysis and parameter optimization.

## Key Features
* **Engle-Granger Cointegration Engine:** Auto-identifies trading pairs using rolling ADF statistical tests and calculated Engle-Granger critical values.
* **Hybrid Execution Stack:** Automatically runs compiled C++ vector engines (`pybind11`) for low-latency signal computation with seamless, pure-Python fallback.
* **Vectorized Backtest Engine:** Simulates historical pairs trading, calculates dynamic spread hedge ratios, and logs portfolio statistics.
* **Performance Analysis:** Generates institutional-grade backtest plots, cumulative returns, and risk-adjusted return ratios (Sharpe, Drawdown).

---

## Technical Architecture

```mermaid
graph TD
    A[Data Fetcher: Yahoo Finance] --> B[Cointegration Engine]
    B -->|Calculate Hedge Ratio| C[OLS Regression]
    C -->|Construct Spread| D[Spread Signal Processor]
    subgraph Hybrid Processing Layer
        D -->|Compiled Engine| E[C++ Pybind11 Processor]
        D -->|Fallback Engine| F[Vectorized Numpy Processor]
    end
    E --> G[Backtester Engine]
    F --> G[Backtester Engine]
    G --> H[Institutional Metrics & Plotting]
```

---

## Installation & Setup

Ensure you have Python 3.10+ and a C++ compiler (MSVC for Windows, GCC for Linux/macOS) installed.

1. **Clone & Initialize Environment:**
   ```bash
   cd statistical-arbitrage-framework
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate
   ```

2. **Install Core Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Build the C++ Extension:**
   ```bash
   pip install -e .
   ```

---

## Execution Guide

### Run End-to-End Backtest
Executes data collection, cointegration detection, spread modeling, and saves a performance chart to `backtest_results.png`:
```bash
python main.py
```

### Run Performance Benchmarks
Measures system latency down to the nanosecond level across a 100,000 bar dataset:
```bash
python benchmark.py
```

### Run Test Suite
Launches our comprehensive test coverage:
```bash
pytest -v
```

---

## Benchmark Metrics
*(Executed on Intel Core i7 / AMD Ryzen 7)*

| Metric | Pure Python Fallback | Native C++ Engine (MSVC compiled) | Speedup |
| :--- | :--- | :--- | :--- |
| **Total Time (100k Bars)** | ~120 ms | **< 8 ms** | **~15x Speedup** |
| **Latency per Tick** | ~1.2 μs | **< 80 ns** | **Ultra-Low Latency** |
