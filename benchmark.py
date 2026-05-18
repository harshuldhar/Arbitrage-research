import time
import numpy as np
from statarb_cpp import compute_signals

def run_benchmark():
    np.random.seed(42)
    # Generate 100,000 price ticks to simulate standard trading bars
    spread = np.random.normal(0, 1, 100000)
    window = 20
    entry_z = 2.0
    exit_z = 0.5
    
    print("--------------------------------------------------")
    print("MFT LATENCY BENCHMARK: Vectorized Signal Processor")
    print("--------------------------------------------------")
    
    # Run once to warm up JIT/cache
    _ = compute_signals(spread, window, entry_z, exit_z)
    
    t0 = time.perf_counter()
    signals = compute_signals(spread, window, entry_z, exit_z)
    t1 = time.perf_counter()
    
    elapsed_ms = (t1 - t0) * 1000
    avg_ns = (elapsed_ms / len(spread)) * 1_000_000
    
    # Try importing fallback directly to compare speeds if C++ compiled
    try:
        from _statarb_cpp import compute_signals as cpp_signals
        is_cpp = True
    except ImportError:
        is_cpp = False
        
    print(f"Dataset Size: {len(spread):,} bars")
    print(f"Total Execution Time: {elapsed_ms:.4f} ms")
    print(f"Average Latency per tick: {avg_ns:.2f} ns")
    print(f"Engine Type: {'Native C++ (Compiled)' if is_cpp else 'Pure Python (Fallback)'}")
    print("--------------------------------------------------")

if __name__ == "__main__":
    run_benchmark()
