import numpy as np

def load_dummy_ecg(num_samples=2000, length=1250):
    """
    Generates synthetic sine-wave ECG-like signals
    for initial testing.
    """
    signals = []
    for _ in range(num_samples):
        t = np.linspace(0, 1, length)
        signal = np.sin(2 * np.pi * 5 * t)  # base rhythm
        noise = np.random.normal(0, 0.1, length)
        signals.append(signal + noise)

    return np.array(signals)
