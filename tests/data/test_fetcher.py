import pandas as pd
from src.data.fetcher import fetch_pair_data

def test_fetch_pair_data(mocker):
    # Mock yfinance download
    mock_data = pd.DataFrame({
        ('Close', 'PEP'): [100, 101, 102],
        ('Close', 'KO'): [50, 51, 52]
    }, index=pd.date_range("2023-01-01", periods=3))
    
    mocker.patch('yfinance.download', return_value=mock_data)
    
    df = fetch_pair_data('PEP', 'KO', '2023-01-01', '2023-01-03')
    assert 'PEP' in df.columns
    assert 'KO' in df.columns
    assert len(df) == 3
    assert df['PEP'].iloc[0] == 100
