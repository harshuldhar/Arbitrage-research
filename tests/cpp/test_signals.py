import numpy as np
from statarb_cpp import compute_signals

def test_compute_signals():
    spread = np.array([0.0, 1.0, 2.0, 3.0, -1.0, -2.0, -3.0], dtype=np.float64)
    # window=3, entry_z=1.5, exit_z=0.5
    signals = compute_signals(spread, 3, 1.5, 0.5)
    
    assert len(signals) == len(spread)
    assert signals.dtype == np.int32
