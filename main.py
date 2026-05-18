import matplotlib.pyplot as plt
from src.data.fetcher import fetch_pair_data
from src.stats.cointegration import check_cointegration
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
    
    is_coint, p_val = check_cointegration(df[ticker1], df[ticker2])
    print(f"Cointegration p-value: {p_val:.4f} - {'Cointegrated' if is_coint else 'Not Cointegrated'}")
    
    print("Running accelerated backtest...")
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
