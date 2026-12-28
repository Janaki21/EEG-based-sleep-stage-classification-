"""Surrogate signals that keep an epoch's linear structure and destroy the rest."""
import numpy as np


def iaaft(x, rng, n_iter=100):
    """Same amplitude distribution (exactly) and power spectrum (closely) as x."""
    amp, sorted_x = np.abs(np.fft.rfft(x)), np.sort(x)
    y, prev = rng.permutation(x), None
    for _ in range(n_iter):
        s = np.fft.rfft(y)
        z = np.fft.irfft(amp * np.exp(1j * np.angle(s)), n=len(x))
        rank = np.argsort(np.argsort(z))
        y = sorted_x[rank]
        if prev is not None and np.array_equal(rank, prev):
            break
        prev = rank
    return y


def spectrum_error(x, y):
    """Relative error between amplitude spectra; 0 is a perfect match."""
    a, b = np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(y))
    return float(np.sqrt(((a - b) ** 2).sum() / (a ** 2).sum()))
