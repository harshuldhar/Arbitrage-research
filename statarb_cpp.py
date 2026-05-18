import numpy as np

try:
    # Try importing the compiled C++ extension
    from _statarb_cpp import compute_signals
except ImportError:
    # Fallback to pure Python if C++ is not compiled
    def compute_signals(spread: np.ndarray, window: int, entry_z: float, exit_z: float) -> np.ndarray:
        size = len(spread)
        result = np.zeros(size, dtype=np.int32)
        position = 0
        
        for i in range(size):
            if i < window - 1:
                result[i] = 0
                continue
                
            window_slice = spread[i - window + 1 : i + 1]
            mean = np.mean(window_slice)
            stddev = np.std(window_slice)
            
            z_score = 0 if stddev == 0 else (spread[i] - mean) / stddev
            
            if position == 0:
                if z_score > entry_z:
                    position = -1
                elif z_score < -entry_z:
                    position = 1
            elif position == -1 and z_score < exit_z:
                position = 0
            elif position == 1 and z_score > -exit_z:
                position = 0
                
            result[i] = position
            
        return result
