import yfinance as yf
import pandas as pd

def fetch_pair_data(ticker1: str, ticker2: str, start_date: str, end_date: str) -> pd.DataFrame:
    data = yf.download([ticker1, ticker2], start=start_date, end=end_date)
    if isinstance(data.columns, pd.MultiIndex):
        df = data['Close'].copy()
    else:
        df = pd.DataFrame()
    return df
